// Native PJSR 2.0 objects only. DO NOT include StarDetector.jsh: it shadows
// the native detector with a different legacy JavaScript implementation.
function plain(value) {
   if (value === undefined) return null;
   if (typeof value === "bigint") return value <= BigInt(Number.MAX_SAFE_INTEGER) && value >= BigInt(Number.MIN_SAFE_INTEGER) ? Number(value) : String(value);
   if (typeof value === "number") return isFinite(value) ? value : String(value);
   if (value === null || typeof value !== "object") return value;
   if (value instanceof Point) return {x:value.x,y:value.y};
   if (value instanceof Rect) return {x0:value.x0,y0:value.y0,x1:value.x1,y1:value.y1};
   if (typeof value.length === "number") return Array.from(value).map(plain);
   return String(value);
}
function snapshot(object, fields) {
   var result = {};
   fields.forEach(function(key) { if (typeof object[key] !== "undefined") result[key] = plain(object[key]); });
   return result;
}
function configure(object, type, parameters) {
   var result = {};
   Object.keys(parameters || {}).forEach(function(key) {
      if (!(key in object)) throw new Error("Unknown native parameter: " + key);
      var value = parameters[key];
      if (value && typeof value === "object" && "enum" in value) {
         value = type[value.enum];
         if (typeof value !== "number") throw new Error("Unknown native enum: " + parameters[key].enum);
      }
      object[key] = value;
      result[key] = plain(object[key]);
   });
   return result;
}
function saveImage(image, path) {
   var output = new FileFormatInstance(new FileFormat(".xisf", false, true));
   if (!output.create(path,"no-compress-data no-embedded-data max-inline-block-size 0")) throw new Error("Cannot create " + path);
   try {
      var d = new ImageDescription;
      d.bitsPerSample = image.bitsPerSample;
      d.ieeefpSampleFormat = image.sampleType === PixelSampleType.Float;
      if (!output.setOptions(d) || !output.writeImage(image)) throw new Error("Cannot write " + path);
   } finally {output.close();}
}
var detectorFields = ["structureLayers","noiseLayers","hotPixelFilterRadius","noiseReductionFilterRadius",
   "sensitivity","peakResponse","brightThreshold","maxDistortion","minStructureSize","minStarSize",
   "minSNR","upperLimit","localDetectionFilterRadius","localMaximaDetectionLimit","allowClusteredSources",
   "noLocalMaximaDetection","fitPSF","psfType","psfElliptic","psfCentroidTolerance","invert"];
var psfFields = ["A","B","b0","beta","c0","celestial","circular","flux","function","functionName",
   "fwhmX","fwhmY","fwtmX","fwtmY","isValid","mad","q0","signal","signalCount","status","statusText",
   "sx","sy","theta","value","volume","x","y"];
function fitPSF(image, item) {
   var sources = item.sources;
   if (item.source_file) sources = JSON.parse(File.readTextFile(item.source_file)).sources;
   var functionName = item.function || "Moffat4";
   var fn = PSFunction[functionName];
   if (typeof fn !== "number") throw new Error("Unknown PSFunction " + functionName);
   return sources.map(function(source) {
      var center = source.center || [source.x + (item.center_offset || 0), source.y + (item.center_offset || 0)];
      var rect = source.rect || [source.x0,source.y0,source.x1,source.y1];
      var p = new PSF;
      p.fitSource(image,new Point(center[0],center[1]),new Rect(rect[0],rect[1],rect[2],rect[3]),
                  fn,!!item.circular,item.tolerance === undefined ? 1e-8 : item.tolerance,
                  item.growth === undefined ? 1 : item.growth);
      var result = snapshot(p,psfFields);
      result.input_center = center; result.input_rect = rect;
      result.bounds = plain(p.bounds()); result.fwtmBounds = plain(p.fwtmBounds());
      return result;
   });
}
function imageCase(item, row, directory) {
   var window = ImageWindow.open(item.image,"",item.inputHints || "fits-keywords normalize")[0];
   try {
      var image = window.mainView.image;
      row.image = snapshot(image,["width","height","numberOfChannels","bitsPerSample","sampleType"]);
      if (item.kind === "WaveletTransform") {
         var specification = JSON.parse(File.readTextFile(item.kernel_file));
         var kernel = new Matrix(specification[item.kernel_key || "raw_float32"],
                                 specification.shape[0],specification.shape[1]);
         row.kernel = specification[item.kernel_key || "raw_float32"];
         var layers = image.aTrousWaveletTransform(kernel,item.layers || 2,0,item.layer_state);
         layers.forEach(function(layer,index) {
            if (layer !== null) {saveImage(layer,directory+"/layer_"+index+".xisf");layer.free();}
         });
         row.source_noiseKSigma_j1 = plain(image.noiseKSigma(1,3,0.01,10));
         row.noise_note = "source_noiseKSigma_j1 uses public Image built-in scaling function; not a statistic computed on the explicit custom kernel layer";
      } else if (item.kind === "PSFSamplingAudit") {
         // This reconstructs the PUBLIC source control loop with native image
         // median calls; it is not a dump of hidden PSF internal state.
         row.audit_semantics = "PSFEstimator.cpp public adaptive loop; native Image.median, not hidden FMatrix::Median state";
         var requests = JSON.parse(File.readTextFile(item.source_file)).sources;
         row.traces = requests.map(function(source) {
            var size = Math.max(source.rect[2]-source.rect[0],source.rect[3]-source.rect[1]);
            var r = [Math.trunc(source.center[0]+0.5-size),Math.trunc(source.center[1]+0.5-size),
                     Math.trunc(source.center[0]+0.5+size),Math.trunc(source.center[1]+0.5+size)];
            var trace = [], previous = 1;
            for (var iteration=0;iteration<4096;++iteration) {
               var median = image.median(new Rect(r[0],r[1],r[2],r[3]));
               var stop = previous <= median || (previous-median)/previous < 0.01;
               trace.push({rect:r.slice(),median:median,previous:previous,stop:stop});
               if (stop) return {index:source.index,center:source.center,input_rect:source.rect,trace:trace};
               previous=median;r[0]--;r[1]--;r[2]++;r[3]++;
            }
            throw new Error("Adaptive audit loop did not stop");
         });
      } else if (item.kind === "GaussianConvolution") {
         var base = new Image(image);
         base.morphologicalTransformation(MorphologicalOp.Median,[1,1,1,1,1,1,1,1,1]);
         saveImage(base,directory+"/median3.xisf");
         row.kernels = {};
         var supplied = item.kernel_file ? JSON.parse(File.readTextFile(item.kernel_file)) : null;
         row.kernel_source = supplied ? item.kernel_file : "native Matrix.gaussianFilterBySize";
         item.sizes.forEach(function(size) {
            var kernel = supplied ? new Matrix(supplied[size].matrix.flat(),size,size) : Matrix.gaussianFilterBySize(size);
            var vector = supplied ? supplied[size].row : kernel.rowVector(size >> 1);
            var matrix = [];
            for (var y=0;y<size;++y) {matrix[y]=[];for(var x=0;x<size;++x)matrix[y][x]=kernel.at(y,x);}
            row.kernels[size] = {matrix:matrix,row:plain(vector)};
            if (item.horizontal_only) {
               var delta = new Array(size).fill(0);delta[size >> 1] = 1;
               var horizontal = new Image(base);horizontal.convolveSeparable(vector,delta);
               saveImage(horizontal,directory+"/horizontal_"+size+".xisf");horizontal.free();
            }
            ["separable","full"].forEach(function(mode) {
               var smooth = new Image(base);
               if (mode === "separable") smooth.convolveSeparable(vector,vector);
               else smooth.convolve(kernel);
               saveImage(smooth,directory+"/smooth_"+size+"_"+mode+".xisf");
               var high = new Image(base);high.apply(smooth,ImageOp.Sub);high.truncate();high.rescale();
               saveImage(high,directory+"/highpass_"+size+"_"+mode+".xisf");
               high.free();smooth.free();
            });
         });
         base.free();
      } else if (item.kind === "PSF") row.fits = fitPSF(image,item);
      else if (item.kind === "StarDetector") {
         var detector = new StarDetector;
         row.defaults = snapshot(detector,detectorFields);
         row.applied = configure(detector,PSFunction,item.parameters);
         row.controls = snapshot(detector,detectorFields);
         var structureMap = detector.structureMap(image);
         saveImage(structureMap,directory + "/structure_map.xisf"); structureMap.free();
         var structures = detector.structures(image);
         saveImage(structures,directory + "/structures.xisf"); structures.free();
         var nativeStars = detector.stars(image);
         row.final_controls = snapshot(detector,detectorFields);
         row.stars = nativeStars.map(function(s) {
            return snapshot(s,["pos","rect","srect","size","flux","bkg","mad","signal","x","y"]);
         });
         if (item.fit_functions) {
            row.fits = {};
            var sources = nativeStars.slice(0,item.fit_limit || 32).map(function(s) {
               return {center:[s.pos.x,s.pos.y],rect:[s.rect.x0,s.rect.y0,s.rect.x1,s.rect.y1]};
            });
            item.fit_functions.forEach(function(fn) {
               row.fits[fn] = fitPSF(image,{sources:sources,function:fn,tolerance:item.fit_tolerance || 1e-6,
                                         circular:false,growth:1});
            });
         }
      } else if (item.kind === "ImageStats") {
         row.stats = {};
         ["median","MAD","Sn","stdDev","mean","twoSidedMAD","twoSidedBiweightMidvariance"].forEach(function(name) {
            row.stats[name] = plain(image[name]());
         });
         row.noiseKSigma = plain(image.noiseKSigma());
         row.noiseMRS = {};
         [2,3,4,5,6].forEach(function(n) {row.noiseMRS[n] = plain(image.noiseMRS(n));});
         if (item.background_scale) {
            var samples = image.mmtBackgroundResidual(item.background_scale);
            row.mmt_background_count = samples.length;
            if (samples.length === image.width*image.height*image.numberOfChannels) {
               var residual = new Image(samples,image.width,image.height,image.numberOfChannels);
               saveImage(residual,directory + "/mmt_background_residual.xisf"); residual.free();
            } else {
               // The native estimator can omit invalid/zero samples. Preserve
               // its exact packed vector; do not invent a spatial mapping.
               var path = directory + "/mmt_background_residual.json";
               File.writeTextFile(path,JSON.stringify(Array.from(samples)));
               row.json_outputs = [{path:path,dtype:"<f4",shape:[samples.length]}];
            }
         }
         if (item.mmt_layers) {
            var small = new Image(image);
            // Installed include/pjsr/Interpolation.jsh: NearestNeighbor = 0.
            small.interpolation = 0;
            small.resample(item.mmt_resample || 0.25);
            saveImage(small,directory + "/mmt_input.xisf");
            item.mmt_layers.forEach(function(n) {
               var state = new Array(n+1).fill(false);state[n] = true;
               var layers = small.multiscaleMedianTransform(n,0,state);
               saveImage(layers[n],directory + "/mmt_residual_"+n+".xisf"); layers[n].free();
            });
            small.free();
         }
      } else throw new Error("Unsupported image case kind: " + item.kind);
   } finally {window.forceClose();}
}
function nativeProcess(item,row,config) {
   var constructors = {ImageCalibration:ImageCalibration,ImageIntegration:ImageIntegration,
      SubframeSelector:SubframeSelector,StarAlignment:StarAlignment,LocalNormalization:LocalNormalization,
      CosmeticCorrection:CosmeticCorrection,FastIntegration:FastIntegration,DrizzleIntegration:DrizzleIntegration};
   var type = constructors[item.process];
   if (!type) throw new Error("Unsupported native process " + item.process);
   var p = new type;
   var defaultSource = p.toSource(), defaultFields = [];
   defaultSource.replace(/\bP\.([A-Za-z_][A-Za-z_0-9]*)\s*=/g,function(match,name) {
      if (defaultFields.indexOf(name) < 0) defaultFields.push(name);return match;
   });
   row.defaults = snapshot(p,defaultFields);
   row.enums = {};
   var enumPattern = new RegExp("\\b"+item.process+"\\.([A-Za-z_][A-Za-z_0-9]*)", "g");
   defaultSource.replace(enumPattern,function(match,name) {
      if (typeof type[name] === "number") row.enums[name] = type[name];return match;
   });
   (item.enum_names || []).forEach(function(name) {
      if (typeof type[name] === "number") row.enums[name] = type[name];
   });
   row.applied = configure(p,type,item.parameters);
   File.writeTextFile(config.root+"/"+item.name+"_instance.js",p.toSource());
   if (item.dump_only) return;
   if (!p.executeGlobal()) throw new Error("Native process returned false");
   var resultSource = p.toSource();
   File.writeTextFile(config.root+"/"+item.name+"_result_instance.js",resultSource);
   var resultFields = [];
   resultSource.replace(/\bP\.([A-Za-z_][A-Za-z_0-9]*)\s*=/g,function(match,name) {
      if (resultFields.indexOf(name) < 0) resultFields.push(name);return match;
   });
   row.result_fields = snapshot(p,resultFields);
   row.result_tables = snapshot(p,["imageData","outputData","measurements","locationEstimates","scaleEstimates","scaleFactors"]);
   ImageWindow.windows.forEach(function(window) {
      var path = config.root+"/"+item.name+"/"+window.mainView.id+".xisf";
      if (!window.saveAs(path,false,false,false,false,"no-compress-data no-embedded-data max-inline-block-size 0"))
         throw new Error("Cannot save native output " + path);
      row.outputs.push(path);window.forceClose();
   });
}
function pointMatcher(item,row) {
   var fixture = JSON.parse(File.readTextFile(item.fixture));
   var matcher = new RANSACPointMatcher;
   var fields = ["tolerance","maxIterations","transformation","isValid","rmsError","numberOfIterations","bestIteration","index"];
   row.defaults = snapshot(matcher,fields);
   row.applied = configure(matcher,PointMatcherTransformation,item.parameters || {});
   row.matched = matcher.match(fixture.reference.map(function(p) {return new Point(p[0],p[1]);}),
                               fixture.source.map(function(p) {return new Point(p[0],p[1]);}));
   row.result = snapshot(matcher,fields);
   row.H = [];
   for (var y=0;y<3;++y) {row.H[y]=[];for(var x=0;x<3;++x)row.H[y][x]=matcher.H.at(y,x);}
}
function main() {
   var config = JSON.parse(File.readTextFile(GLASS_ORACLE_CONFIG));
   var report = {schema_version:1,native_reference_only:true,completed:false,cases:[]};
   report.pixinsight_version = [CoreApplication.versionMajor,CoreApplication.versionMinor,
                               CoreApplication.versionRelease].join(".");
   report.pixinsight_build = CoreApplication.versionBuild;
   report.native_enums = {};
   ["Auto","NearestNeighbor","Bilinear","BicubicSpline","BicubicBSpline","Lanczos3","Lanczos4","Lanczos5",
    "MitchellNetravaliFilter","CatmullRomSplineFilter","CubicBSplineFilter"].forEach(function(key) {
      if (typeof StarAlignment[key] === "number") report.native_enums["StarAlignment."+key] = StarAlignment[key];
   });
   console.beginLog(config.root+"/native.log");
   try {
      (config.conversions || []).forEach(function(c) {
         var w = ImageWindow.open(c.source,"",c.inputHints || "")[0];
         if (!w.saveAs(c.target,false,false,false,false,"no-compress-data")) throw new Error("Cannot convert input");
         w.forceClose();
      });
      config.cases.forEach(function(item) {
         var row = {name:item.name,kind:item.kind || item.process,ok:false,outputs:[]};
         try {
            if (item.kind === "RANSACPointMatcher") pointMatcher(item,row);
            else if (item.process) nativeProcess(item,row,config);
            else imageCase(item,row,config.root+"/"+item.name);
            row.ok = true;
         } catch(e) {
            row.error = String(e); console.criticalln("ORACLE_ERROR "+item.name+" "+e);
            ImageWindow.windows.forEach(function(w) {w.forceClose();});
         }
         report.cases.push(row);
         File.writeTextFile(config.root+"/native_report.json",JSON.stringify(report,null,2));
      });
      report.completed = true;
   } finally {
      File.writeTextFile(config.root+"/native_report.json",JSON.stringify(report,null,2));
      console.endLog();
   }
}
main();
