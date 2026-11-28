// Original adapter. The installed vendor script is included, never copied here.
#engine v8
#include "GLASS_WBPP_MAIN"

function glassCalibrationParameters(group) {
   return {optimizeMasterDark: group.optimizeMasterDark,
      forceNoDark: group.forceNoDark, forceNoFlat: group.forceNoFlat,
      overrideDark: group.overrideDark ? {group_id: group.overrideDark.id} : null,
      overrideFlat: group.overrideFlat ? {group_id: group.overrideFlat.id} : null,
      lightOutputPedestalMode: group.lightOutputPedestalMode,
      lightOutputPedestal: group.lightOutputPedestal,
      lightOutputPedestalLimit: group.lightOutputPedestalLimit,
      "ccData.enabled": group.ccData.enabled, "ccData.highSigma": group.ccData.highSigma,
      "ccData.CCTemplate": group.ccData.CCTemplate};
}

function glassInputGroup(group) {
   return {id: group.id, mode: group.mode, image_type: group.imageType,
      is_active: group.isActive, is_hidden: group.isHidden, has_master: group.hasMaster,
      is_cfa: group.isCFA, size: {width: group.size.width, height: group.size.height},
      filter: group.filter, binning: group.binning, exposure_s: group.exposureTime,
      calibration_parameters: glassCalibrationParameters(group),
      source_frames: group.fileItems.map(function(item) {
         return {source_path: item.filePath, enabled: item.enabled,
            image_type: item.imageType, is_master: item.isMaster};
      })};
}

function glassGroupMatches(selector, group) {
   if (group.mode !== BPP.GroupingMode.PRE) return false;
   for (var key in selector) {
      var expected = selector[key], actual;
      if (key === "group_id") actual = group.id;
      else if (key === "width" || key === "height") actual = group.size[key];
      else if (key === "source_path") {
         var wanted = expected.replace(/\\/g, "/").toLowerCase();
         if (!group.source_frames.some(function(f) {
            return f.source_path.replace(/\\/g, "/").toLowerCase() === wanted;
         })) return false;
         continue;
      } else actual = group[key];
      if (actual !== expected) return false;
   }
   return true;
}

function glassBindGroupOverrides(requests, groups) {
   var bindings = [], written = {};
   requests.forEach(function(request, index) {
      var selected = groups.filter(function(g) { return glassGroupMatches(request.selector, g); });
      if (selected.length !== request.expected_matches)
         throw new Error("Group override " + index + " matched " + selected.length +
            " PRE groups; expected " + request.expected_matches);
      selected.forEach(function(group) {
         if (group.has_master) throw new Error("Cannot calibrate an already-master group");
         var values = JSON.parse(JSON.stringify(request.parameters));
         Object.keys(values).forEach(function(name) {
            var identity = group.id + "/" + name;
            if (written[identity]) throw new Error("Overlapping group overrides: " + identity);
            written[identity] = true;
            if ((name === "overrideDark" || name === "overrideFlat") && values[name] !== null) {
               var references = groups.filter(function(g) { return glassGroupMatches(values[name], g); });
               if (references.length !== 1) throw new Error(name + " must select exactly one PRE group");
               var ref = references[0];
               if (ref.binning !== group.binning || ref.size.width !== group.size.width ||
                   ref.size.height !== group.size.height ||
                   (name === "overrideFlat" && ref.is_cfa !== group.is_cfa))
                  throw new Error(name + " selects an incompatible calibration group");
               values[name] = {group_id: ref.id};
            }
         });
         bindings.push({override_index: index, group_id: group.id, parameters: values,
            before: group.calibration_parameters});
      });
   });
   return bindings;
}

function glassApplyGroupBindings(bindings) {
   bindings.forEach(function(binding) {
      var group = engine.groupsManager.getGroupByID(binding.group_id);
      if (!group) throw new Error("Override group disappeared after reconstruction: " + binding.group_id);
      Object.keys(binding.parameters).forEach(function(name) {
         var value = binding.parameters[name];
         if (name === "overrideDark" || name === "overrideFlat") {
            group[name] = value === null ? undefined : engine.groupsManager.getGroupByID(value.group_id);
            if (value !== null && !group[name]) throw new Error("Calibration reference group disappeared");
         } else if (name === "ccData.enabled") group.enableCC(value);
         else if (name === "ccData.highSigma") group.setCcHighSigma(value);
         else if (name === "ccData.CCTemplate") group.setCcTemplate(value);
         else group[name] = value;
      });
      binding.after = glassCalibrationParameters(group);
      Object.keys(binding.parameters).forEach(function(name) {
         if (JSON.stringify(binding.parameters[name]) !== JSON.stringify(binding.after[name]))
            throw new Error("Native group override did not apply: " + binding.group_id + "." + name);
      });
   });
}

function glassPrepareMain() {
   var config = JSON.parse(File.readTextFile(GLASS_PREPARE_CONFIG));
   var result = {schema_version: 1, status: "running", backend: "pixinsight_native",
      final_integration_executed: false, groups: [], operations: []};
   try {
      CoreApplication.ensureMinimumVersion(1, 9, 5);
      if (BPP.Version.WBPP_VERSION !== "3.1.2") throw new Error("This adapter requires WBPP 3.1.2");
      result.pixinsight_version = [CoreApplication.versionMajor, CoreApplication.versionMinor,
         CoreApplication.versionRelease].join(".");
      result.pixinsight_build = CoreApplication.versionBuild;
      if (result.pixinsight_version !== "1.9.5" || result.pixinsight_build !== 1706)
         throw new Error("This adapter was verified for PixInsight 1.9.5 build 1706 only");
      var enumInstance = new ImageIntegration;
      result.native_enums = {"BPP.REJECTION_AUTO": BPP.REJECTION_AUTO};
      ["Average", "Median", "Minimum", "Maximum", "NoRejection", "MinMax", "PercentileClip",
       "SigmaClip", "WinsorizedSigmaClip", "AveragedSigmaClip", "LinearFit", "Rejection_ESD",
       "Rejection_RCR", "CCDClip", "DontCare", "PSFSignalWeight", "PSFSNR", "PSFScaleSNR",
       "SNREstimate", "CSVWeightsFile", "NoNormalization", "Multiplicative", "AdditiveWithScaling",
       "LocalNormalization", "NoRejectionNormalization", "Scale", "EqualizeFluxes",
       "LocalRejectionNormalization"].forEach(function(name) {
         var value = ImageIntegration[name];
         if (typeof value === "undefined") value = enumInstance[name];
         if (typeof value === "number") result.native_enums["ImageIntegration." + name] = value;
      });
      // Automation imports explicit parameters into fresh defaults. Keep all
      // persistence inside this job instead of changing the user's WBPP cache.
      WBPPUtils.cacheFName = function() { return config.root + "/wbpp_execution.cache"; };
      WBPPUtils.runningConfigurationFName = function() { return config.root + "/wbpp_running.json"; };
      engine.parametersManager.setDefaultParameters();
      engine.autoIntegrationMode = false;
      if (config.input_transport === "json_file_list") {
         // Same input ordering, native header reader and directory filters as
         // BPP-Automation.parseFileParameters; only transport changes.
         parseFileParameters = function(nativeEngine) {
            config.files.forEach(function(path) {
               console.noteln("add file: <raw>" + path + "</raw>");
               nativeEngine.addFile(path);
            });
            config.directories.forEach(function(path) {
               console.noteln("add directory: <raw>" + path + "</raw>");
               var formats = new OpenFileDialog;
               formats.loadImageFilters();
               var filters = formats.filters[0];
               filters.shift();
               filters = filters.concat(filters.map(function(value) { return value.toUpperCase(); }));
               var files = new FileList(path, filters, false);
               files.files.forEach(function(filePath) { nativeEngine.addFile(filePath); });
            });
         };
         result.input_transport = {kind: "json_file_list", file_count: config.files.length,
            directory_count: config.directories.length};
      }
      if (config.group_overrides && config.group_overrides.length) {
         var calibrationEnums = new ImageCalibration;
         var pedestalLiteral = ImageCalibration.OutputPedestal_Literal;
         var pedestalAuto = ImageCalibration.OutputPedestal_Auto;
         if (typeof pedestalLiteral === "undefined") pedestalLiteral = calibrationEnums.OutputPedestal_Literal;
         if (typeof pedestalAuto === "undefined") pedestalAuto = calibrationEnums.OutputPedestal_Auto;
         result.native_enums["ImageCalibration.OutputPedestal_Literal"] = pedestalLiteral;
         result.native_enums["ImageCalibration.OutputPedestal_Auto"] = pedestalAuto;
         if (pedestalLiteral !== 0 || pedestalAuto !== 1)
            throw new Error("Unexpected native output pedestal enum values");
         var nativeInitialize = engine.pipelineManager.initializeExecution;
         engine.pipelineManager.initializeExecution = function() {
            var before = engine.groupsManager.groups.map(glassInputGroup);
            var bindings = glassBindGroupOverrides(config.group_overrides, before);
            result.group_override_evidence = {requested: config.group_overrides,
               before_groups: before, applied: bindings};
            glassApplyGroupBindings(bindings);
            // Same group reconstruction used by the GUI. Native 3.1.2's group
            // cache omits lightOutputPedestalLimit, so reapply after rebuilding.
            engine.reconstructGroups(true);
            glassApplyGroupBindings(bindings);
            nativeInitialize.call(this);
            result.calibration_processes = [];
            var nativeContainer = engine.processContainer;
            // Native methods can be immutable. Wrap the container instead of
            // assigning a replacement to a native instance's add() method.
            engine.processContainer = {add: function(process) {
               var processSource = process.toSource();
               if (/new ImageCalibration\b/.test(processSource)) {
                  var fields = {};
                  ["optimizeDarks", "darkOptimizationLow", "darkOptimizationWindow",
                   "masterBiasEnabled", "masterBiasPath", "masterDarkEnabled", "masterDarkPath",
                   "masterFlatEnabled", "masterFlatPath", "calibrateDark", "calibrateFlat",
                   "outputPedestalMode", "outputPedestal", "autoPedestalLimit",
                   "cosmeticCorrectionHigh", "cosmeticHighSigma"].forEach(function(name) {
                     fields[name] = process[name];
                  });
                  var instancePath = config.root + "/native_calibration_" +
                     result.calibration_processes.length + ".js";
                  File.writeTextFile(instancePath, processSource);
                  result.calibration_processes.push({parameters: fields,
                     target_frames: process.targetFrames, instance_path: instancePath});
               }
               nativeContainer.add(process);
            }, toSource: function() { return nativeContainer.toSource.apply(nativeContainer, arguments); }};
         };
      }
      // Build the normal integrate=true pipeline so WBPP includes its
      // pre-registration BadFramesRejection operation. Defer only the final
      // light ImageIntegration operations; LN reference integration runs
      // inside a different operation and remains fully native.
      var nativeBuild = engine.pipelineManager.buildExecutionPipeline;
      result.deferred_final_integration = [];
      engine.pipelineManager.buildExecutionPipeline = function() {
         nativeBuild.call(this);
         // Native master creation can replace calibration groups' file lists.
         // Preserve their real pre-execution membership before any operation runs.
         result.input_groups = engine.groupsManager.groups.map(glassInputGroup);
         engine.operationQueue.operations = engine.operationQueue.operations.filter(function(entry) {
            var op = entry.operation;
            if (op instanceof engine.ImageIntegrationOperation && op.group && op.group.imageType === ImageType.Light) {
               result.deferred_final_integration.push({name: op.name, group_id: op.group.id});
               return false;
            }
            if (op instanceof engine.FastIntegrationOperation || op instanceof engine.DrizzleIntegrationOperation ||
                op instanceof engine.RGBRecombinationOperation || op instanceof engine.PlateSolveOperation)
               throw new Error("Unsupported final-stage branch in native preparation: " + op.name);
            return true;
         });
         engine.operationQueue.operations.forEach(function(entry, index) { entry.operation.__index__ = index; });
         File.writeTextFile(config.root + "/native_prepare.json", JSON.stringify(result, null, 2));
      };
      BPPmain(false, BPP.Version.WBPP_ID, BPP.Version.WBPP_TITLE,
         "GLASSNativePrepare/", BPP.Version.WBPP_VERSION);
      if (!engine || !engine.automationMode) throw new Error("WBPP did not remain in automation mode");
      if (!engine.integrate || !result.deferred_final_integration.length)
         throw new Error("Native final integration was not explicitly deferred");
      result.wbpp_version = engine.version;
      result.log_path = engine.logsFileName || null;
      result.effective_parameters_path = config.root + "/effective_wbpp_parameters.json";
      File.writeTextFile(result.effective_parameters_path,
         engine.parametersManager.exportParameters(true, true));
      result.operations = engine.operationQueue.operations.map(function(entry) {
         var op = entry.operation;
         return {name: op.name || op.constructor.name, status: op.status,
            message: op.statusMessage || null, elapsed_s: op.executionTime,
            group_id: op.group ? op.group.id : null};
      });
      result.operation_status_names = {"0": "ready", "1": "running", "2": "done", "3": "failed", "4": "canceled"};
      result.groups = engine.groupsManager.groups.map(function(group) {
         var active = group.activeFrames();
         return {
            id: group.id, mode: group.mode, image_type: group.imageType,
            is_post_light: group.imageType === ImageType.Light && group.mode === BPP.GroupingMode.POST,
            is_active: group.isActive, is_hidden: group.isHidden,
            filter: group.filter, binning: group.binning, exposure_s: group.exposureTime,
            size: group.size, is_cfa: group.isCFA,
            fast_integration_enabled: group.fastIntegrationData.enabled,
            drizzle_enabled: group.isDrizzleEnabled(),
            effective_final_integration: group.imageType === ImageType.Light ? {
               combination: engine.combination[BPP.imageTypeIndex(ImageType.Light)],
               requested_rejection: engine.rejection[BPP.imageTypeIndex(ImageType.Light)],
               resolved_rejection: engine.rejection[BPP.imageTypeIndex(ImageType.Light)] === BPP.REJECTION_AUTO
                  ? group.bestRejectionMethod() : engine.rejection[BPP.imageTypeIndex(ImageType.Light)],
               active_frame_count: active.length,
               subframe_weighting_enabled: engine.subframeWeightingEnabled,
               subframes_weights_method: engine.subframesWeightsMethod,
               min_weight: engine.minWeight,
               esd_outliers_fraction: engine.ESD_Outliers[BPP.imageTypeIndex(ImageType.Light)],
               esd_alpha: engine.ESD_Significance[BPP.imageTypeIndex(ImageType.Light)]
            } : null,
            registration_reference: group.__reference_frame__ || null,
            ln_reference: group.__ln_reference_frame__ || null,
            masters: group.masterFiles,
            all_frames: group.fileItems.map(function(item) {
               return {source_path: item.filePath, enabled: item.enabled,
                  current: item.current, processed: item.processed,
                  descriptors: item.descriptor, normalization_files: item.localNormalizationFile};
            }),
            active_frames: active.map(function(frame) {
               return {source_path: frame.fileItem.filePath,
                  registered_path: frame.current || null,
                  xnml_path: frame.localNormalizationFile || null,
                  drizzle_path: frame.drizzleFile || null,
                  associated_id: frame.associatedID,
                  descriptor: frame.descriptor || null,
                  is_registration_reference: frame.isReference,
                  registered_exists: typeof frame.current === "string" && File.exists(frame.current),
                  xnml_exists: typeof frame.localNormalizationFile === "string" && File.exists(frame.localNormalizationFile)};
            })
         };
      });
      var prepared = result.groups.filter(function(g) {
         return g.is_post_light && g.is_active && !g.is_hidden;
      });
      if (!prepared.length) throw new Error("WBPP produced no active POST light groups");
      for (var i = 0; i < prepared.length; ++i) {
         if (prepared[i].active_frames.length < 3)
            throw new Error("WBPP group has fewer than three prepared frames: " + prepared[i].id);
         if (prepared[i].active_frames.some(function(f) { return !f.registered_exists || !f.xnml_exists; }))
            throw new Error("WBPP group is missing registered or normalization files: " + prepared[i].id);
      }
      if (result.operations.some(function(op) { return op.status !== OperationBlockStatus.DONE; }))
         throw new Error("WBPP left failed, canceled, or unfinished operations; inspect the exported operation list");
      result.status = "prepared";
   } catch (e) {
      result.status = "failed";
      result.error = String(e);
      console.criticalln("GLASS native preparation: " + e);
   } finally {
      File.writeTextFile(config.root + "/native_prepare.json", JSON.stringify(result, null, 2));
   }
}
glassPrepareMain();
