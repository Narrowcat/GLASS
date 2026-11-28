"""CPU transport regressions; strict fake statistics, real Python pipeline."""
import copy
import numpy as np
import pytest
from tests import clamped_copy_device_fixture as device
from tests import clamped_copy_store_fixture as storage
from glass.engine import wbpp_measurement_gpu as measurement
from glass.engine import wbpp_final_integration as final
from glass.engine import wbpp_gpu, wbpp_job_runtime

fake_native = device.fake_native
BOUNDARY = np.nextafter(np.float32(1), np.float32(2))
DOMAIN_ERROR = 'measurement input pixels must be finite and normalized to [0,1]'


def test_device_diagnostics_reads_copy_and_preserves_original_bits(fake_native):
    native, calls = fake_native
    source = device.DeviceTensorSentinel((16, 16), label='final')
    source.array = np.full(source.shape, .1, np.float32)
    source.array[0, 0] = BOUNDARY
    original = source.array.view(np.uint32).copy()
    statistics = native.measurement_statistics_device

    def strict(image, *args, **kw):
        if not np.isfinite(image.array).all() or image.array.min()<0 or image.array.max()>1:
            raise ValueError(DOMAIN_ERROR)
        return statistics(image, *args, **kw)

    normalized = []
    def normalize(image):
        result = device.DeviceTensorSentinel(image.shape, label='diagnostic-copy')
        result.array = np.clip(image.array, 0, 1).copy()
        normalized.append(result)
        return result
    native.measurement_statistics_device = strict
    native.measurement_normalize_xisf_device = normalize
    with pytest.raises(ValueError, match='finite and normalized'):
        measurement.evaluate_integration_image_device_gpu(source)
    calls.clear()
    result = measurement.evaluate_integration_image_device_gpu(source, clamp_domain=True)
    assert len(normalized)==1 and all(call[1] is normalized[0] for call in calls)
    assert normalized[0].array.max()==1
    np.testing.assert_array_equal(source.array.view(np.uint32), original)
    assert source.array[0, 0]==BOUNDARY
    assert result['audit']['diagnostic_input_domain']=='clamped_copy'
    assert result['audit']['input_reader_normalization']=='none_process_pixels'
    assert result['context']=='ImageIntegration_final_diagnostics'


def test_default_device_diagnostics_keeps_existing_transport(fake_native):
    _, calls = fake_native
    source = device.DeviceTensorSentinel(label='unchanged')
    result = measurement.evaluate_integration_image_device_gpu(source)
    assert all(call[1] is source for call in calls)
    assert not any(call[0]=='normalize_device' for call in calls)
    assert 'diagnostic_input_domain' not in result['audit']


def test_host_option_does_not_modify_output_or_change_weight_policy(monkeypatch):
    source=np.full((16,16), .1, np.float32);source[0,0]=BOUNDARY
    before=source.tobytes();observed=[]
    def cpu_boundary(image, frame_id, **kw):
        observed.append(kw)
        view=np.clip(image,0,1).copy() if kw['input_is_xisf'] else image
        if view.max()>1:raise ValueError(DOMAIN_ERROR)
        return dict(metrics={'sentinel':42},audit={'input_reader_normalization':'xisf_default_cuda'})
    monkeypatch.setattr(measurement,'measure_integration_frame_gpu',cpu_boundary)
    with pytest.raises(ValueError,match='finite and normalized'):
        measurement.evaluate_integration_image_gpu(source)
    result=measurement.evaluate_integration_image_gpu(source,clamp_domain=True)
    assert source.tobytes()==before and result['metrics']=={'sentinel':42}
    assert observed[-1]['weighting']=='SNREstimate' and observed[-1]['require_weight'] is False


@pytest.mark.parametrize('error',[MemoryError('allocation'),RuntimeError('CUDA error')])
def test_real_diagnostic_failure_is_not_suppressed(monkeypatch,error):
    def failed(*a,**kw):raise error
    monkeypatch.setattr(measurement,'measure_integration_frame_gpu',failed)
    with pytest.raises(type(error),match=str(error)):
        measurement.evaluate_integration_image_gpu(np.ones((16,16),np.float32),clamp_domain=True)


@pytest.mark.parametrize('reference',[False,True])
@pytest.mark.parametrize('transform',[None,'divide_maximum','rescale'])
def test_store_final_and_reference_use_same_output_and_reserve_copy(monkeypatch,reference,transform):
    storage.backend(monkeypatch)
    native=wbpp_gpu._backend()
    native.final_integration_diagnostic_scalars=lambda *a,**kw:[1.,1.]
    images=np.full((3,16,16),.2,np.float32)
    if transform=='divide_maximum':images[:,0,0]=np.float32(1.8403626680374146)
    if transform=='rescale':images[:,0,0]=np.float32(-.02)
    published=[]
    def publish(tensor,minimum=0,maximum=1,normalize=False):
        if normalize:
            if minimum<0:
                tensor.array[:]=np.float32((tensor.array-minimum)/(maximum-minimum))
            elif maximum>1:
                tensor.array[:]=np.float32(tensor.array/maximum)
                # Model the already-confirmed 1-ULP vector-rescale boundary.
                tensor.array[0,0]=BOUNDARY
            published.append(tensor.array.copy())
        tensor.published=True
    native.final_integration_publish_plane=publish
    store=storage.Store()
    handles=[store.add(storage.FrameKey(str(i),'registered','process_pixels'),image) for i,image in enumerate(images)]
    estimates=[];original_estimator=measurement.measurement_pipeline_workspace_estimate
    def estimate(shape,**kw):
        value=original_estimator(shape,**kw);estimates.append(copy.deepcopy(value));return value
    monkeypatch.setattr(measurement,'measurement_pipeline_workspace_estimate',estimate)
    monkeypatch.setattr(wbpp_job_runtime,'measurement_admission',lambda value,*a,**kw:value)
    monkeypatch.setattr(wbpp_job_runtime,'operator_gpu_headroom',lambda *a,**kw:32*1024**3)
    measured=[]
    def diagnostic(tensor,**kw):
        measured.append(kw)
        source=np.clip(tensor.array,0,1).copy() if kw['clamp_domain'] else tensor.array
        if source.min()<0 or source.max()>1:raise ValueError(DOMAIN_ERROR)
        names=('noiseScaleLow','noiseScaleHigh','noise','PSFTotalFlux','PSFTotalPowerFlux','PSFTotalMeanFlux',
               'PSFTotalMeanPowerFlux','MStar','NStar','PSFCount')
        return dict(metrics={**dict.fromkeys(names,1.),'noiseAlgorithm':'mrs'},audit={})
    monkeypatch.setattr(measurement,'evaluate_integration_image_device_gpu',diagnostic)
    result=final.integrate_store_gpu(store,handles,[None]*3,[1.]*3,
        output_key=storage.FrameKey('master',1,'process_pixels'),reference_mode=reference,
        normalization='none',wbpp_parameters={'rejection':'none','evaluateSNR':True})
    assert result.audit['output_range']['transform']==transform
    assert measured[0]['clamp_domain'] is (transform is not None)
    expected_bytes=16*16*4 if transform is not None else 0
    assert estimates[0]['normalization_output_bytes']==expected_bytes
    caps=estimates[0]['workspace_limits']
    assert estimates[0]['reserve_bytes']==max(caps[k] for k in ('statistics','detector','psf','summary'))+expected_bytes
    np.testing.assert_array_equal(store.entries[result.pixel_handle]['array'].view(np.uint32),published[0].view(np.uint32))
    assert result.audit['active_frame_ids']==['0','1','2']
    assert store.pins==store.workspaces==0
