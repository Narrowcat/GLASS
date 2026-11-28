// Original test harness: run native PixInsight processes on explicit probe inputs.
// The Python launcher prepends GLASS_PROBE_CONFIG with an absolute JSON file path.
function main() {
   var config = JSON.parse(File.readTextFile(GLASS_PROBE_CONFIG));
   var report = {schema_version: 1, cases: [], completed: false};
   var enums = new ImageIntegration;
   report.native_enums = {};
   ["Average", "Median", "Minimum", "Maximum", "NoRejection", "MinMax", "PercentileClip",
    "SigmaClip", "WinsorizedSigmaClip", "AveragedSigmaClip", "LinearFit", "Rejection_ESD",
    "Rejection_RCR", "CCDClip", "DontCare", "PSFSignalWeight", "PSFSNR", "PSFScaleSNR",
    "SNREstimate", "CSVWeightsFile", "NoNormalization", "Multiplicative", "AdditiveWithScaling",
    "LocalNormalization", "NoRejectionNormalization", "Scale", "EqualizeFluxes",
    "LocalRejectionNormalization"].forEach(function(name) {
      var value = ImageIntegration[name];
      if (typeof value === "undefined") value = enums[name];
      if (typeof value === "number") report.native_enums["ImageIntegration." + name] = value;
   });
   console.beginLog(config.root + "/native.log");
   try {
      if (config.readback) {
         report.readback = [];
         for (var b = 0; b < config.readback.length; ++b) {
            var rb = ImageWindow.open(config.readback[b], "", config.readbackHints || "")[0];
            var samples = {};
            for (var label in config.coordinates_yx) {
               var coord = config.coordinates_yx[label];
               samples[label] = rb.mainView.image.sample(coord[1], coord[0]);
            }
            report.readback.push({path: config.readback[b], samples: samples});
            rb.forceClose();
         }
      }
      if (config.conversions) {
         for (var c = 0; c < config.conversions.length; ++c) {
            var w = ImageWindow.open(config.conversions[c].source)[0];
            if (!w.saveAs(config.conversions[c].target, false, false, false, false, "no-compress-data"))
               throw new Error("Cannot convert native input");
            w.forceClose();
         }
      }
      for (var i = 0; i < config.cases.length; ++i) {
         var item = config.cases[i];
         var row = {name: item.name, process: item.process, ok: false, outputs: []};
         try {
            var P;
            var type;
            if (item.process === "ImageCalibration") {
               P = new ImageCalibration;
               type = ImageCalibration;
            } else if (item.process === "ImageIntegration") {
               P = new ImageIntegration;
               type = ImageIntegration;
            } else {
               throw new Error("Unsupported process: " + item.process);
            }
            for (var key in item.parameters) {
               if (!(key in P)) throw new Error("Unknown process field: " + key);
               var value = item.parameters[key];
               if (value !== null && typeof value === "object" && !Array.isArray(value) && "enum" in value) {
                  var enumValue = type[value.enum];
                  if (typeof enumValue === "undefined") enumValue = P[value.enum];
                  if (typeof enumValue !== "number") throw new Error("Unknown enum: " + value.enum);
                  value = enumValue;
               }
               P[key] = value;
            }
            File.writeTextFile(config.root + "/" + item.name + "_instance.js", P.toSource());
            console.writeln("PROBE_START " + item.name);
            if (!P.executeGlobal()) throw new Error("Native process returned false");
            File.writeTextFile(config.root + "/" + item.name + "_result_instance.js", P.toSource());
            if (item.process === "ImageIntegration") row.image_data = P.imageData;
            if (item.process === "ImageIntegration") {
               var windows = ImageWindow.windows;
               for (var j = 0; j < windows.length; ++j) {
                  var path = config.root + "/" + item.name + "/" + windows[j].mainView.id + ".xisf";
                  if (!windows[j].saveAs(path, false, false, false, false, "no-compress-data"))
                     throw new Error("Cannot save output " + path);
                  row.outputs.push(path);
                  windows[j].forceClose();
               }
            }
            row.ok = true;
         } catch (e) {
            row.error = String(e);
            console.criticalln("PROBE_ERROR " + item.name + " " + e);
            var leftover = ImageWindow.windows;
            for (var k = 0; k < leftover.length; ++k) leftover[k].forceClose();
         }
         report.cases.push(row);
         File.writeTextFile(config.root + "/native_report.json", JSON.stringify(report, null, 2));
      }
      if (config.bundles) {
         report.bundles = [];
         config.bundles.forEach(function(bundle) {
            if (File.exists(bundle.path)) throw new Error("Bundle output already exists: " + bundle.path);
            var writer = new FileFormatInstance(new FileFormat(".xisf", false, true));
            if (!writer.create(bundle.path, "no-compress-data", bundle.images.length))
               throw new Error("Cannot create native output bundle");
            try {
               bundle.images.forEach(function(item) {
                  var window = ImageWindow.open(item.path)[0];
                  try {
                     var description = new ImageDescription;
                     description.bitsPerSample = window.bitsPerSample;
                     description.ieeefpSampleFormat = window.isFloatSample;
                     description.imageType = window.imageType;
                     if (!writer.setOptions(description)) throw new Error("Cannot set bundle image format");
                     writer.keywords = window.keywords;
                     window.mainView.exportProperties(writer);
                     writer.setImageId(item.id);
                     if (!writer.writeImage(window.mainView.image)) throw new Error("Cannot write bundle image");
                  } finally { window.forceClose(); }
               });
            } finally { writer.close(); }
            report.bundles.push(bundle);
         });
      }
      report.completed = true;
   } finally {
      File.writeTextFile(config.root + "/native_report.json", JSON.stringify(report, null, 2));
      console.endLog();
   }
}
main();
