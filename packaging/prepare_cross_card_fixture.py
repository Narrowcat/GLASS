"""Prepare a small real raw-input fixture without running any GPU processing."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import numpy as np
from astropy.io import fits


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--remote-root',required=True)
    args=parser.parse_args()
    b=Path('C:/wbpp195_benchmark_20261008/official20_algorithm_v1')
    manifest=json.loads((b/'input_manifest.json').read_text())
    assert manifest['counts']==dict(bias=5,dark=5,flat=5,light=20)
    args.out.mkdir(parents=True,exist_ok=False)
    size=1024;y=(6422-size)//2;x=(9600-size)//2
    rows=[]
    for source in manifest['files']:
        original=Path(source['path']);before=original.stat()
        assert sha(original)==source['sha256']
        target=args.out/'input'/source['relative_path'];target.parent.mkdir(parents=True,exist_ok=True)
        with fits.open(original,memmap=True,do_not_scale_image_data=True,uint=False) as hdus:
            hdu=hdus[0];assert hdu.data.shape==(6422,9600)
            assert hdu.header['BITPIX']==16 and hdu.header['BZERO']==32768 and hdu.header.get('BSCALE',1)==1
            values=(hdu.data[y:y+size,x:x+size].astype(np.int32)+32768).astype(np.uint16)
            header=hdu.header.copy()
            for key in ('CHECKSUM','DATASUM'):
                header.pop(key,None)
            header['HISTORY']='GPUWBPP cross-card fixture: center1024-square raw crop, not a full-resolution benchmark'
            fits.PrimaryHDU(values,header).writeto(target,overwrite=False)
        with fits.open(target,memmap=False,uint=True) as hdus:
            assert np.array_equal(hdus[0].data,values)
        after=original.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        rows.append(dict(source_id=source['new_fixture_source_id'],original=str(original),
                         original_sha256=source['sha256'],crop_relative_path='input/'+source['relative_path'],
                         crop_sha256=sha(target),bytes=target.stat().st_size,origin_xy=[x,y],shape=[size,size]))
    request=json.loads((b/'operator_full20_plan_v24/request.json').read_text())
    remote=Path(args.remote_root)
    request['input_root']=str(remote/'cross_card_fixture/input')
    request['output_dir']=str(remote/'runs/raw_crop_card')
    request['options']['timeout_seconds']=300
    (args.out/'request.template.json').write_text(json.dumps(request,indent=2)+'\n',encoding='utf8')
    proof=dict(scope='Original35raw center1024 crop: stage/function/resource test, no full-resolution time/official accuracy claim',
               GPU_started=False,original_input_manifest_sha256=sha(b/'input_manifest.json'),files=rows,
               input_counts=manifest['counts'],scientific_parameters_unchanged=True)
    (args.out/'manifest.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    archive=Path(str(args.out)+'.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED) as out:
        for file in args.out.rglob('*'):
            if file.is_file():out.write(file,file.relative_to(args.out.parent).as_posix())
    print(json.dumps(dict(status='prepared_GPU_not_started',archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive))))


if __name__=='__main__':
    main()
