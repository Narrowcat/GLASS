// Development-only native LN model oracle. Inputs and outputs are explicit files.
function main() {
   var config = JSON.parse(File.readTextFile(GLASS_LN_CONFIG));
   var report = {schema_version: 1, native_reference_only: true, completed: false, cases: []};
   console.beginLog(config.root + "/native.log");
   try {
      for (var i = 0; i < config.cases.length; ++i) {
         var item = config.cases[i];
         var row = {name: item.name, ok: false, outputs: []};
         try {
            var ref = ImageWindow.open(item.reference)[0];
            ref.mainView.id = "ln_probe_reference";
            var target = ImageWindow.open(item.target)[0];
            target.mainView.id = "ln_probe_target";
            var P = new LocalNormalization;
            P.referenceIsView = true;
            P.referencePathOrViewId = ref.mainView.id;
            P.outputDirectory = config.root + "/" + item.name;
            P.outputHints = "no-compress-data";
            P.showBackgroundModels = true;
            P.showRejectionMaps = true;
            P.showLocalScaleModels = true;
            P.noGUIMessages = true;
            P.useFileThreads = false;
            for (var key in item.parameters) {
               if (!(key in P)) throw new Error("Unknown LN parameter: " + key);
               var value = item.parameters[key];
               if (value !== null && typeof value === "object" && "enum" in value) {
                  var e = LocalNormalization[value.enum];
                  if (typeof e === "undefined") e = P[value.enum];
                  if (typeof e !== "number") throw new Error("Unknown LN enum: " + value.enum);
                  value = e;
               }
               P[key] = value;
            }
            File.writeTextFile(config.root + "/" + item.name + "/instance.js", P.toSource());
            console.writeln("LN_MODEL_PROBE_START " + item.name);
            if (!P.executeOn(target.mainView, false)) throw new Error("Native LN returned false");
            File.writeTextFile(config.root + "/" + item.name + "/result_instance.js", P.toSource());
            var windows = ImageWindow.windows;
            for (var j = 0; j < windows.length; ++j) {
               var w = windows[j];
               var path = config.root + "/" + item.name + "/" + w.mainView.id + ".xisf";
               if (!w.saveAs(path, false, false, false, false, "no-compress-data"))
                  throw new Error("Cannot save oracle output: " + path);
               row.outputs.push({path: path, id: w.mainView.id, width: w.mainView.image.width,
                                 height: w.mainView.image.height, bits: w.bitsPerSample,
                                 float_samples: w.isFloatSample});
            }
            if (item.global_model !== false) {
               P.referenceIsView = false;
               P.referencePathOrViewId = item.reference;
               var targetRows = [];
               var globalTargets = item.global_targets || [item.target];
               for (var g = 0; g < globalTargets.length; ++g)
                  targetRows.push([true, globalTargets[g]]);
               P.targetItems = targetRows;
               if (!P.executeGlobal()) throw new Error("Native LN global model returned false");
            }
            row.ok = true;
         } catch (e) {
            row.error = String(e);
            console.criticalln("LN_MODEL_PROBE_ERROR " + item.name + " " + e);
         } finally {
            var opened = ImageWindow.windows;
            for (var k = 0; k < opened.length; ++k) opened[k].forceClose();
         }
         report.cases.push(row);
         File.writeTextFile(config.root + "/native_report.json", JSON.stringify(report, null, 2));
      }
      report.completed = true;
   } finally {
      File.writeTextFile(config.root + "/native_report.json", JSON.stringify(report, null, 2));
      console.endLog();
   }
}
main();
