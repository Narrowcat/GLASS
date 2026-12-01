/* Controller for the installed WBPP widgets. The launcher includes them. */

const glassBayerPatterns = ["auto", "RGGB", "BGGR", "GBRG", "GRBG", "GRGB", "GBGR", "RGBG", "BGRG"];
const glassDebayerMethods = ["superpixel", "bilinear", "vng"];

function GlassPanelAdapter(configuration) {
   this.configuration = configuration;
   this.frameSettingsKey = (configuration.settingsKeyBase || "GLASS") + "/FrameList";
   this.instance = Math.random().toString(16).slice(2);
   this.serial = 0;
   this.sourceSerial = 0;
   this.frames = {};
   this.nativeFileInfo = {};
   this.pending = [];
   this.lastInventoryKey = null;
   this.lastResult = null;
   this.lastProducts = null;
}

GlassPanelAdapter.prototype.bridge = function(command, arguments_, payload, asynchronous) {
   if (!File.directoryExists(this.configuration.controlRoot))
      File.createDirectory(this.configuration.controlRoot, true);
   const fileBase = this.configuration.controlRoot + "/call-" + Date.now() + "-" + this.instance + "-" + ++this.serial;
   const reply = fileBase + ".response.json";
   const args = ["-I", "-B", this.configuration.bridge, reply, command].concat(arguments_ || []);
   const execution = {process: new ExternalProcess(), path: reply, cancelPath: fileBase + ".cancel",
                      request: fileBase + ".request.json", effectiveRequest: fileBase + ".effective-request.json"};
   let ownedByCaller = false;
   try {
      if (payload !== undefined) {
         File.writeTextFile(execution.request, JSON.stringify(payload));
         args.push("--request", execution.request);
      }
      execution.process.start(this.configuration.python, args);
      if (asynchronous) {
         ownedByCaller = true;
         return execution;
      }
      while (execution.process.isRunning || execution.process.isStarting)
         execution.process.waitForFinished(200);
      return this.readResponse(reply);
   } finally {
      if (!ownedByCaller)
         this.removeBridgeFiles(execution);
   }
};

GlassPanelAdapter.prototype.removeBridgeFiles = function(execution) {
   [execution.path, execution.request, execution.effectiveRequest, execution.cancelPath].forEach(function(path) {
      if (path && File.exists(path))
         File.remove(path);
   });
   const root = this.configuration.controlRoot;
   const finder = new FileFind();
   if (finder.begin(root + "/." + File.extractNameAndExtension(execution.path) + ".*.tmp")) {
      try {
         do {
            if (finder.isFile)
               File.remove(root + "/" + finder.name);
         } while (finder.next());
      } finally {
         finder.end();
      }
   }
};

GlassPanelAdapter.prototype.readResponse = function(path) {
   if (!File.exists(path))
      throw new Error("GLASS did not write a response. Check the installed Python runtime.");
   const response = JSON.parse(File.readTextFile(path));
   if (response.status === "rejected")
      throw new Error(response.error.code + " - " + response.error.message);
   return response;
};

GlassPanelAdapter.prototype.groupingKeywords = function() {
   return engine.keywords.list.map(function(item) {
      const mode = item.mode === BPP.KeywordMode.PREPOST ? "prepost"
                 : item.mode === BPP.KeywordMode.POST ? "post" : "pre";
      return item.name + " " + mode;
   }).join(";");
};

GlassPanelAdapter.prototype.groupingSettings = function() {
   return {darkExposureTolerance: engine.darkExposureTolerance,
      lightExposureTolerance: engine.lightExposureTolerance,
      lightExposureTolerancePost: engine.lightExposureTolerancePost,
      groupingKeywordsEnabled: engine.groupingKeywordsEnabled,
      keywords: this.groupingKeywords(), imageRegistration: engine.imageRegistration,
      detectMasterIncludingFullPath: engine.detectMasterIncludingFullPath,
      fitsCoordinateConvention: this.fitsOrientation()};
};

GlassPanelAdapter.prototype.pathKey = function(path) {
   return path.replace(/\\/g, "/").toLowerCase();
};

GlassPanelAdapter.prototype.addFile = function(path, imageType, filter, binning, exposure) {
   if (typeof path !== "string" || !File.exists(path))
      return {success: false, message: "Input file is missing."};
   const key = this.pathKey(path);
   if (this.frames[key])
      return {success: false, message: "This file is already in the list."};
   const type = {};
   type[ImageType.Bias] = "bias";
   type[ImageType.Dark] = "dark";
   type[ImageType.Flat] = "flat";
   type[ImageType.Light] = "light";
   const metadata = {};
   if (type[imageType])
      metadata.image_type = type[imageType];
   if (typeof filter === "string" && filter.trim().length > 0 && filter !== "?")
      metadata.filter = filter;
   if (typeof binning === "number" && binning > 0)
      metadata.binning = binning;
   if (typeof exposure === "number" && exposure >= 0)
      metadata.exposure_s = exposure;
   const smartNaming = Boolean(engine.smartNamingOverride);
   if (smartNaming) {
      const info = WBPPUtils.keywords.readFileInfos(path, engine.imageProcessor.inputHints(), true);
      if (!info.success)
         return {success: false, message: info.message};
      this.nativeFileInfo[key] = info;
      if (!metadata.image_type && type[info.imageType])
         metadata.image_type = type[info.imageType];
      if (metadata.filter === undefined && info.filter)
         metadata.filter = info.filter;
      if (metadata.binning === undefined && info.binning > 0)
         metadata.binning = info.binning;
      if (metadata.exposure_s === undefined && info.exposureTime !== null && info.exposureTime >= 0)
         metadata.exposure_s = info.exposureTime;
   }
   const row = {source_id: "F" + ++this.sourceSerial, path: path, metadata: metadata, smartNaming: smartNaming};
   this.frames[key] = row;
   this.pending.push(row);
   return {success: true};
};

GlassPanelAdapter.prototype.cfaSettings = function(group) {
   if (!group.isCFA)
      return false;
   const outputs = ["rgb", "channels", "both"];
   const pattern = glassBayerPatterns[group.CFAPattern], method = glassDebayerMethods[group.debayerMethod];
   const output = outputs[engine.debayerOutputMethod];
   if (!pattern || !method || !output)
      throw new Error("Unknown Bayer settings in the selected group.");
   const channels = ["R", "G", "B"].filter(function(channel) {
      return output === "rgb" || engine["debayerActiveChannel" + channel];
   });
   if (channels.length === 0)
      throw new Error("Choose an active Debayer output channel.");
   return {pattern: pattern, method: method, output: output, channels: channels,
           preserve_white_balance: engine.preserveWhiteBalance};
};

GlassPanelAdapter.prototype.editableFrames = function(includeDisabled) {
   const list = [], seen = {};
   const adapter = this;
   engine.groupsManager.groupsForMode(BPP.GroupingMode.PRE).forEach(function(group) {
      if (group.__purged__)
         return;
      group.fileItems.forEach(function(item) {
         if (item.__purged__)
            return;
         const key = adapter.pathKey(item.filePath);
         const row = adapter.frames[key];
         if (row) {
            row.enabled = item.enabled;
            if (group.imageType === ImageType.Light || group.imageType === ImageType.Flat)
               row.cfa = adapter.cfaSettings(group);
         }
         if (row && !seen[key] && (includeDisabled || item.enabled && group.isActive)) {
            seen[key] = true;
            list.push(row);
         }
      });
   });
   this.pending.forEach(function(row) {
      const key = adapter.pathKey(row.path);
      if (!seen[key])
         list.push(row);
   });
   return list.sort(function(a, b) { return Number(a.source_id.slice(1)) - Number(b.source_id.slice(1)); });
};

GlassPanelAdapter.prototype.rebuild = function() {
   const rows = this.editableFrames(true);
   const payload = {api_version: "1", frames: rows.map(function(row) {
      const result = {source_id: row.source_id, path: row.path, metadata: row.metadata};
      if (row.cfa !== undefined)
         result.cfa = row.cfa;
      return result;
   }), parameters: this.groupingSettings()};
   const serialized = JSON.stringify(payload);
   if (serialized === this.lastInventoryKey)
      return;
   const oldGroups = {}, enabled = {}, original = {};
   const adapter = this;
   engine.groupsManager.groups.forEach(function(group) {
      oldGroups[group.glassId] = group;
      if (group.mode === BPP.GroupingMode.PRE)
         group.fileItems.forEach(function(item) { enabled[adapter.pathKey(item.filePath)] = item.enabled; });
   });
   rows.forEach(function(row) { original[adapter.pathKey(row.path)] = row; });
   try {
      const plan = this.bridge("wbpp-independent-inventory", [], payload);
      (plan.rejected_frames || []).forEach(function(row) {
         delete original[adapter.pathKey(row.path)];
         engine.diagnosticMessages.push(DiagnosticsManager.errorPrefix +
            adapter.escape(row.path + ": " + row.message) + DiagnosticsManager.errorPostfix);
      });
      const files = {}, cached = {}, type = {bias: ImageType.Bias, dark: ImageType.Dark, flat: ImageType.Flat, light: ImageType.Light};
      plan.frames.forEach(function(frame) {
         const size = {width: frame.width, height: frame.height};
         const master = Boolean(frame.header_summary.glass_master_state);
         const key = adapter.pathKey(frame.path);
         const smartNaming = original[key] && original[key].smartNaming;
         const native = adapter.nativeFileInfo[key] || WBPPUtils.keywords.readFileInfos(
            frame.path, engine.imageProcessor.inputHints(), Boolean(smartNaming));
         if (native.success)
            cached[key] = native;
         const fileKeywords = {};
         (native.keywords || []).forEach(function(keyword) {
            if (keyword.name !== "HISTORY")
               fileKeywords[keyword.name] = keyword.strippedValue;
         });
         let matchingSizes;
         if (master && frame.frame_type === "flat" && native.preovscw > 0 && native.preovsch > 0) {
               matchingSizes = {};
               matchingSizes[BPP.GroupingMode.PRE] = {width: native.preovscw, height: native.preovsch};
         }
         const item = new FileItem(frame.path.replace(/\\/g, "/"), type[frame.frame_type],
            frame.filter || "", frame.binning_x, frame.exposure_s || 0, fileKeywords, size,
            matchingSizes, Boolean(frame.header_summary.cfa_pattern), master, {},
            {observationDate: native.observationDate || frame.date_obs || "", timestamp: native.timestamp,
             ra: native.centerRA == null ? NaN : native.centerRA, dec: native.centerDec == null ? NaN : native.centerDec,
             pixelSize: native.pixelSize == null ? NaN : native.pixelSize, focalLength: native.focalLength == null ? NaN : native.focalLength},
            native.overscan);
         item.createdWithSmartNamingEnabled = Boolean(smartNaming);
         item.glassSourceId = frame.id;
         if (enabled[key] !== undefined)
            item.enabled = enabled[key];
         else if (original[key] && original[key].enabled === false)
            item.enabled = false;
         files[frame.id] = item;
      });
      const replaced = plan.groups.concat(plan.post_groups).map(function(row) {
         const group = new FrameGroup(type[row.group_type], row.filter, row.binning, row.exposure_s || 0,
            row.pre_overscan_size || row.size,
            Boolean(row.is_cfa), undefined, Boolean(row.has_master), row.keywords || {}, row.mode);
         group.glassId = row.id;
         const ids = row.has_master ? row.source_frames.map(function(member) { return member.id; }) : row.frame_ids;
         group.fileItems = ids.map(function(id) { return files[id]; });
         if (group.fileItems.length > 0) {
            const first = original[adapter.pathKey(group.fileItems[0].filePath)];
            if (first && first.cfa) {
               group.CFAPattern = glassBayerPatterns.indexOf(first.cfa.pattern);
               group.debayerMethod = glassDebayerMethods.indexOf(first.cfa.method);
            }
         }
         group.exposureTimes = group.fileItems.map(function(item) { return item.exposureTime; })
            .filter(function(value, index, all) { return index === all.indexOf(value); });
         const old = oldGroups[row.id];
         if (old)
            ["isActive", "forceNoDark", "forceNoFlat", "optimizeMasterDark", "overrideDark", "overrideFlat",
             "lightOutputPedestalMode", "lightOutputPedestal", "lightOutputPedestalLimit",
             "ccData", "drizzleData", "fastIntegrationData", "glassAutomaticFast", "CFAPattern", "debayerMethod", "frameFilterConfig"]
               .forEach(function(name) { group[name] = old[name]; });
         return group;
      });
      const byId = {};
      replaced.forEach(function(group) { byId[group.glassId] = group; });
      replaced.forEach(function(group) {
         ["overrideDark", "overrideFlat"].forEach(function(name) {
            if (group[name])
               group[name] = byId[group[name].glassId];
         });
      });
      if (this.restoredGroups) {
         this.restoreGroups(replaced, this.restoredGroups);
         this.restoredGroups = null;
      }
      engine.groupsManager.groups = replaced;
      engine.groupsManager.cache = {};
      engine.groupsManager.__pathIndex = undefined;
      this.frames = original;
      this.nativeFileInfo = cached;
      this.pending = [];
      this.lastInventoryKey = serialized;
   } catch (error) {
      this.pending.forEach(function(row) { delete adapter.frames[adapter.pathKey(row.path)]; });
      this.pending = [];
      engine.diagnosticMessages.push(DiagnosticsManager.errorPrefix + this.escape(error.message) + DiagnosticsManager.errorPostfix);
   }
};

GlassPanelAdapter.prototype.escape = function(message) {
   return String(message).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
};

GlassPanelAdapter.prototype.fitsOrientation = function() {
   if (engine.fitsCoordinateConvention !== 0)
      return engine.fitsCoordinateConvention;
   if (this.defaultFitsOrientation)
      return this.defaultFitsOrientation;
   let probe = this.configuration.orientationProbe;
   if (!probe || !File.exists(probe))
      probe = this.bridge("wbpp-panel-orientation-probe").path;
   const windows = ImageWindow.open(probe);
   if (windows.length !== 1)
      throw new Error("PixInsight could not resolve the global FITS orientation.");
   try {
      const image = windows[0].mainView.image;
      const first = image.sample(0, 0, 0), second = image.sample(0, 1, 0);
      if (first === second)
         throw new Error("The FITS orientation probe has lost its distinct rows.");
      this.defaultFitsOrientation = first > second ? 1 : 2;
      return this.defaultFitsOrientation;
   } finally {
      windows[0].forceClose();
   }
};

GlassPanelAdapter.prototype.cosmeticTemplate = function(iconId) {
   const instance = ProcessInstance.fromIcon(iconId);
   if (!(instance instanceof CosmeticCorrection))
      throw new Error("The process icon " + iconId + " is unavailable or is not CosmeticCorrection.");
   const spec = this.schema.properties.process_templates.additionalProperties.properties.parameters.properties;
   const parameters = {};
   Object.keys(spec).forEach(function(key) {
      if (key === "defects") {
         const columns = ["defectEnabled", "defectIsRow", "defectAddress", "defectIsRange", "defectBegin", "defectEnd"];
         if (!Array.isArray(instance.defects))
            throw new Error("Unable to read defects from CosmeticCorrection icon " + iconId + ".");
         parameters.defects = instance.defects.map(function(row) {
            if (!Array.isArray(row) || row.length !== columns.length)
               throw new Error("Unexpected defect table in CosmeticCorrection icon " + iconId + ".");
            const result = {};
            columns.forEach(function(name, index) { result[name] = row[index]; });
            return result;
         });
      } else {
         if (instance[key] === undefined)
            throw new Error("Missing CosmeticCorrection parameter " + key + " in " + iconId + ".");
         parameters[key] = instance[key];
      }
   });
   return {process: "CosmeticCorrection", parameters: parameters};
};

GlassPanelAdapter.prototype.request = function(preview) {
   const frames = this.editableFrames(false).map(function(row) {
      const result = {source_id: row.source_id, path: row.path, metadata: row.metadata};
      if (row.cfa !== undefined)
         result.cfa = row.cfa;
      return result;
   });
   if (frames.length === 0)
      throw new Error("Add enabled input frames first.");
   const hasOutput = engine.outputDirectory && File.directoryExists(engine.outputDirectory);
   if (!hasOutput && !preview)
      throw new Error("Select an existing output directory.");
   const persisted = JSON.parse(engine.parametersManager.exportParameters(true, true)).data;
   const schema = this.schema.properties;
   const settings = {};
   const frameSelectionByKey = {};
   if (Array.isArray(engine.frameSelectionDefaultConfig)) {
      engine.frameSelectionDefaultConfig.forEach(function(item) {
         if (item && item.key)
            frameSelectionByKey[item.key] = item;
      });
   }
   Object.keys(schema.wbpp_parameters.properties).forEach(function(name) {
      const indexed = /^(.+)_([1-4])$/.exec(name);
      const dotted = /^frameSelection\.([^.]+)\.([^.]+)$/.exec(name);
      if (indexed && Array.isArray(persisted[indexed[1]])) {
         const val = persisted[indexed[1]][parseInt(indexed[2], 10) - 1];
         if (val !== null && val !== undefined)
            settings[name] = val;
      } else if (dotted && frameSelectionByKey[dotted[1]]) {
         const entry = frameSelectionByKey[dotted[1]];
         const field = dotted[2];
         if (field === "formula")
            settings[name] = entry.formula === undefined || entry.formula === null ? "" : String(entry.formula);
         else if (entry[field] !== null && entry[field] !== undefined)
            settings[name] = entry[field];
      } else if (persisted[name] !== null && Object.prototype.hasOwnProperty.call(persisted, name)) {
         settings[name] = persisted[name];
      }
   });
   settings.keywords = this.groupingKeywords();
   settings.fitsCoordinateConvention = this.fitsOrientation();
   const overrides = this.groupOverrides(false);
   const templates = {};
   const adapter = this;
   overrides.forEach(function(override) {
      const icon = override.parameters["ccData.CCTemplate"];
      if (icon && !templates[icon])
         templates[icon] = adapter.cosmeticTemplate(icon);
   });
   const cwd = (hasOutput ? engine.outputDirectory : this.configuration.controlRoot).replace(/\\/g, "/").replace(/\/$/, "");
   const enabledIds = new Set(frames.map(function(row) { return row.source_id; }));
   const disabled = new Set();
   engine.groupsManager.groupsForMode(BPP.GroupingMode.POST).forEach(function(group) {
      if (!group.isActive)
         group.fileItems.forEach(function(item) {
            if (enabledIds.has(item.glassSourceId))
               disabled.add(item.glassSourceId);
         });
   });
   return {api_version: "1", output_dir: cwd + "/GLASS-" + Date.now() + "-" + this.instance + "-" + ++this.serial,
           processing: {mode: "multi_group", frames: frames, disabled_post_source_ids: Array.from(disabled)},
           wbpp_parameters: settings, group_overrides: overrides,
           process_templates: templates,
           options: {interactive_decisions: true, pixinsight_plate_solver: true, checkpoint_policy: "final",
                     mover: true, per_frame: true, adaptive_batches: true, adaptive_transfers: true,
                     rolling_measurements: true}};
};

GlassPanelAdapter.prototype.groupOverrides = function(includeInactive) {
   const perGroup = this.schema["x-glass-interface"].group_parameters;
   const overrides = [];
   engine.groupsManager.groups.forEach(function(group) {
      if (group.hasMaster)
         return;
      const values = {};
      const imageType = BPP.imageTypeIndex(group.imageType) + 1;
      Object.keys(perGroup).forEach(function(name) {
         const spec = perGroup[name];
         if (name === "fastIntegrationData.enabled" && group.glassAutomaticFast && !group.fastIntegrationData.manuallyChanged)
            return;
         if (spec.image_types.indexOf(imageType) < 0 || (spec.group_modes || [1]).indexOf(group.mode) < 0)
            return;
         const parts = name.split(".");
         let value = parts.length === 1 ? group[name] : group[parts[0]] && group[parts[0]][parts[1]];
         if (name === "frameFilterConfig")
            value = group.getFrameFilterConfig();
         if (value === undefined)
            return;
         if (name === "overrideDark" || name === "overrideFlat") {
            const item = value && value.fileItems.find(function(member) { return member.enabled || includeInactive; });
            value = item ? {source_path: item.filePath, image_type: name === "overrideDark" ? 2 : 3} : null;
         }
         if (JSON.stringify(value) !== JSON.stringify(spec.default))
            values[name] = value;
      });
      const source = group.fileItems.find(function(item) { return item.enabled || includeInactive; });
      if (Object.keys(values).length > 0 && (group.isActive || includeInactive) && source)
         overrides.push({selector: {source_path: source.filePath, mode: group.mode,
                                     image_type: imageType}, parameters: values});
   });
   return overrides;
};

GlassPanelAdapter.prototype.diagnostics = function() {
   engine.diagnosticMessages = [];
   try {
      const plan = this.bridge("wbpp-independent-preflight", [], this.request());
      this.showPipeline(plan);
      engine.diagnosticMessages.push("GLASS plan: " + plan.manifest.frames.length + " frames, " + plan.groups.length
         + " PRE groups, " + plan.post_groups.length + " POST groups.");
      Object.keys(plan.execution_plan.stages).forEach(function(stage) {
         if (plan.execution_plan.stages[stage])
            engine.diagnosticMessages.push("GLASS " + stage);
      });
   } catch (error) {
      this.showPipeline(null, error.message);
      engine.diagnosticMessages.push(DiagnosticsManager.errorPrefix + this.escape(error.message) + DiagnosticsManager.errorPostfix);
   }
};

GlassPanelAdapter.prototype.showPipeline = function(plan, error) {
   const operations = [];
   function add(name, group, status, note) {
      operations.push({operation: {
         name: name, groupDescription: group, status: status, statusMessage: note || "",
         trackable: true, updateGroupDescription: function() {}, spaceRequired: function() { return 0; },
         run: function() { throw new Error("Execute the GLASS job to run this planned operation."); }
      }});
   }
   if (plan) {
      Object.keys(plan.execution_plan.stages).forEach(function(stage) {
         if (!plan.execution_plan.stages[stage])
            return;
         add("GLASS " + stage, stage === "masters" ? "PRE" : "GLASS", OperationBlockStatus.READY);
      });
      const automaticGroups = [];
      plan.post_groups.forEach(function(post) {
         const group = engine.groupsManager.groups.find(function(item) { return item.glassId === post.id; });
         if (group && !group.fastIntegrationData.manuallyChanged) {
            if (group.glassAutomaticFast || post.automatic_fast_integration)
               group.enableFastIntegration(Boolean(post.automatic_fast_integration), false);
            group.glassAutomaticFast = Boolean(post.automatic_fast_integration);
            if (group.glassAutomaticFast)
               automaticGroups.push(group);
         }
      });
      engine.automaticFIgroups = automaticGroups;
   } else if (error) {
      add("GLASS diagnostics", "", OperationBlockStatus.FAILED, String(error));
   }
   engine.operationQueue.operations = operations;
};

GlassPanelAdapter.prototype.refreshPipeline = function() {
   if (this.editableFrames(false).length === 0) {
      this.lastPipelineKey = null;
      this.showPipeline(null);
      return;
   }
   try {
      const request = this.request(true);
      const key = JSON.stringify(Object.assign({}, request, {output_dir: engine.outputDirectory}));
      if (this.lastPipelineKey === key)
         return;
      this.showPipeline(this.bridge("wbpp-independent-preflight", [], request));
      this.lastPipelineKey = key;
   } catch (error) {
      this.lastPipelineKey = null;
      this.showPipeline(null, error.message);
   }
};

GlassPanelAdapter.prototype.restoreFileList = function() {
   const saved = Parameters.has("GLASS_FRAME_LIST") ? Parameters.getString("GLASS_FRAME_LIST")
      : Settings.read(this.frameSettingsKey, DataType.String);
   if (!saved)
      return;
   const state = JSON.parse(saved);
   const rows = Array.isArray(state) ? state : state.frames;
   this.restoredGroups = Array.isArray(state) ? null : state.groups;
   this.pending = [];
   this.frames = {};
   const adapter = this;
   rows.forEach(function(row) {
      if (!File.exists(row.path))
         return;
      adapter.sourceSerial = Math.max(adapter.sourceSerial, Number(row.source_id.slice(1)));
      adapter.frames[adapter.pathKey(row.path)] = row;
      adapter.pending.push(row);
   });
   engine.groupsManager.groups = [];
};

GlassPanelAdapter.prototype.fileListState = function() {
   const disabled = engine.groupsManager.groups.filter(function(group) {
      return !group.isActive && group.fileItems.length > 0;
   }).map(function(group) { return {mode: group.mode, source_path: group.fileItems[0].filePath}; });
   return {frames: this.editableFrames(true), groups: {overrides: this.groupOverrides(true), disabled: disabled}};
};

GlassPanelAdapter.prototype.restoreGroups = function(groups, state) {
   const adapter = this;
   function locate(selector) {
      const path = adapter.pathKey(selector.source_path);
      return groups.find(function(group) {
         return group.mode === (selector.mode || BPP.GroupingMode.PRE) &&
            group.fileItems.some(function(item) { return adapter.pathKey(item.filePath) === path; });
      });
   }
   state.disabled.forEach(function(selector) {
      const group = locate(selector);
      if (group)
         group.isActive = false;
   });
   state.overrides.forEach(function(override) {
      const group = locate(override.selector);
      if (!group)
         return;
      Object.keys(override.parameters).forEach(function(name) {
         const value = override.parameters[name];
         if (name === "overrideDark" || name === "overrideFlat") {
            group[name] = value ? locate(value) : undefined;
         } else if (name === "frameFilterConfig") {
            group.setFrameFilterConfig(value);
         } else {
            const parts = name.split(".");
            if (parts.length === 1)
               group[name] = value;
            else if (group[parts[0]])
               group[parts[0]][parts[1]] = value;
         }
      });
   });
};

GlassPanelAdapter.prototype.bindInstance = function(panel) {
   const adapter = this;
   panel.newInstanceButton.onMousePress = function() {
      this.hasFocus = true;
      engine.parametersManager.exportParameters(false, true);
      Parameters.set("GLASS_FRAME_LIST", JSON.stringify(adapter.fileListState()));
      this.pushed = false;
      this.dialog.newInstance();
   };
};

GlassPanelAdapter.prototype.jobsInMonitor = function(snapshot) {
   const operations = {};
   snapshot.stages.forEach(function(event) {
      const name = event.stage.split("/");
      const status = event.status === "running" ? OperationBlockStatus.RUNNING
                   : event.status === "failed" ? OperationBlockStatus.FAILED : OperationBlockStatus.DONE;
      operations[event.stage] = {name: name.pop(), groupDescription: name.join("/"), status: status,
         elapsed: {value: 0}, executionTime: 0, statusMessage: event.status, hasWarnings: false};
   });
   return Object.keys(operations).map(function(stage) { return operations[stage]; });
};

GlassPanelAdapter.prototype.reviewFrames = function(request) {
   const groups = [];
   const activeFrames = [];
   const saved = [];
   try {
      request.groups.forEach(function(entry) {
         const group = engine.groupsManager.groups.find(function(item) { return item.glassId === entry.group_id; });
         if (!group)
            throw new Error("The GLASS group no longer maps to the open frame table.");
         const candidates = {};
         let maximum = 0;
         entry.candidates.forEach(function(row) {
            candidates[row.source_id] = row;
            if (row.metrics.PSFSignalWeight > maximum)
               maximum = row.metrics.PSFSignalWeight;
         });
         const prior = group.activeFrames;
         const frames = group.activeFrames().filter(function(frame) {
            return Boolean(candidates[frame.fileItem.glassSourceId]);
         });
         frames.forEach(function(frame) {
            const row = candidates[frame.fileItem.glassSourceId];
            const metric = row.metrics;
            frame.setDescriptor(Object.assign({}, metric, {
               PSFSignalWeightNormalized: maximum > 0 ? (metric.PSFSignalWeight || 0) / maximum : 0,
               disabled: Boolean(row.disabled), rejected: false}));
            if (row.preview_path)
               frame.current = row.preview_path.replace(/\\/g, "/");
         });
         activeFrames.push.apply(activeFrames, frames);
         saved.push({group: group, activeFrames: prior});
         group.activeFrames = function() { return frames; };
         if (frames.length > 0)
            groups.push(group);
      });
      if (activeFrames.length === 0)
         return [];
      const dialog = new WBPPFrameSelectionDialog(groups);
      if (this.onReviewDialog)
         this.onReviewDialog(dialog);
      if (dialog.execute() !== StdDialogCode.Ok)
         return null;
      return activeFrames.filter(function(frame) {
         return !frame.descriptor.rejected && !frame.descriptor.disabled;
      }).map(function(frame) { return frame.fileItem.glassSourceId; });
   } finally {
      saved.forEach(function(entry) { entry.group.activeFrames = entry.activeFrames; });
   }
};

GlassPanelAdapter.prototype.reviewLN = function(request, output, process) {
   const entry = request.groups[0];
   const group = engine.groupsManager.groups.find(function(item) { return item.glassId === entry.group_id; });
   if (!group)
      throw new Error("The LocalNormalization group no longer maps to the open frame table.");
   const bySource = {}, byPath = {}, previews = {};
   entry.candidates.forEach(function(row) { bySource[row.source_id] = row; });
   const frames = group.activeFrames().filter(function(frame) { return Boolean(bySource[frame.fileItem.glassSourceId]); });
   frames.forEach(function(frame) {
      const row = bySource[frame.fileItem.glassSourceId];
      frame.setDescriptor(Object.assign({}, row.metrics));
      frame.current = row.preview_path.replace(/\\/g, "/");
      byPath[frame.current] = [row.source_id];
   });
   const adapter = this;
   const formerFrames = group.activeFrames;
   const formerGenerate = engine.imageProcessor.generateLNReference;
   const formerMeasure = engine.subframeAnalyzer.computeDescriptors;
   group.activeFrames = function() { return frames; };
   engine.imageProcessor.generateLNReference = function(_, selected) {
      const ids = selected.map(function(frame) {
         if (!frame.fileItem || !bySource[frame.fileItem.glassSourceId])
            throw new Error("Choose the actual registered source frames for a new reference.");
         return frame.fileItem.glassSourceId;
      });
      const reply = adapter.bridge("wbpp-independent-preview-ln", ["--out", output],
                                  {job_id: request.job_id, token: request.token, selected_source_ids: ids});
      while (!File.exists(reply.response_path)) {
         if (!process.isRunning)
            throw new Error("The GLASS process exited before generating the LN preview.");
         CoreApplication.processEvents();
         process.waitForFinished(100);
      }
      const produced = adapter.readResponse(reply.response_path);
      const path = produced.preview_path.replace(/\\/g, "/");
      const cached = Boolean(previews[path]);
      previews[path] = produced.metrics;
      byPath[path] = ids;
      return {lnReferenceFilePath: path, cached: cached};
   };
   engine.subframeAnalyzer.computeDescriptors = function(items) {
      items.forEach(function(item) {
         const metrics = previews[item.current];
         if (metrics)
            item.setDescriptor(Object.assign({}, metrics));
         else if (!item.descriptor)
            throw new Error("GLASS has no measured descriptors for the selected reference image.");
      });
   };
   try {
      const dialog = new WBPPLocalNormalizationReferenceSelector(group);
      if (this.onReviewLNDialog)
         this.onReviewLNDialog(dialog);
      dialog.execute();
      return dialog.referenceFrame === undefined ? null :
         byPath[dialog.referenceFrame.replace(/\\/g, "/")] || null;
   } finally {
      group.activeFrames = formerFrames;
      engine.imageProcessor.generateLNReference = formerGenerate;
      engine.subframeAnalyzer.computeDescriptors = formerMeasure;
   }
};

GlassPanelAdapter.prototype.pendingDecision = function(output, snapshot, handled) {
   for (let index = snapshot.stages.length - 1; index >= 0; --index) {
      const event = snapshot.stages[index];
      if ((event.stage === "decision_required" || event.stage.endsWith("/decision_required"))
            && event.status === "running" && event.detail_path) {
         const detail = JSON.parse(File.readTextFile(output + "/" + event.detail_path));
         if (!handled[detail.token]) {
            const path = detail.request_path.replace(/\\/g, "/");
            if (!this.pathKey(path).startsWith(this.pathKey(output) + "/decisions/"))
               throw new Error("The decision request belongs outside the active GLASS job.");
            return JSON.parse(File.readTextFile(path));
         }
      }
   }
   return null;
};

GlassPanelAdapter.prototype.stopExecution = function(process) {
   if (!process.isStarting && !process.isRunning)
      return;
   const pid = Number(process.pid);
   if (CoreApplication.platform === "Windows" && process.isRunning && pid > 0) {
      // Terminate the owned tree while the launcher PID is still live (including venv launchers).
      const stopper = new ExternalProcess();
      stopper.start("taskkill.exe", ["/PID", String(pid), "/T", "/F"]);
      if (!stopper.waitForFinished(5000) && (stopper.isRunning || stopper.isStarting)) {
         stopper.kill();
         stopper.waitForFinished(1000);
      }
      if (stopper.exitCode !== 0 && process.isRunning)
         throw new Error("GLASS could not terminate its process tree (PID " + pid + ").");
   } else {
      process.kill();
   }
   process.waitForFinished(5000);
   if (process.isRunning || process.isStarting)
      throw new Error("GLASS could not confirm that its process stopped.");
};

GlassPanelAdapter.prototype.ownedSnapshot = function(output) {
   const path = output + "/job.json";
   try {
      if (File.exists(path)) {
         const snapshot = JSON.parse(File.readTextFile(path));
         if (typeof snapshot.output_dir === "string" && this.pathKey(snapshot.output_dir) === this.pathKey(output) &&
               /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(snapshot.job_id))
            return snapshot;
      }
   } catch (_) {
      // Retry on the next poll if the worker is replacing the Windows snapshot.
   }
   return null;
};

GlassPanelAdapter.prototype.cancelledExecutionResult = function(output, forced) {
   const snapshot = this.ownedSnapshot(output);
   if (snapshot && snapshot.status !== "running")
      return snapshot;
   const result = Object.assign(snapshot || {api_version: "1", output_dir: output}, {
      status: "cancelled", phase: "complete", completed_at: new Date().toISOString(),
      error: {code: "cancelled", message: forced ? "Stopped the GLASS process after the cancellation grace period." :
                                                         "The GLASS process stopped after cancellation."},
      cancellation_cleanup: {forced: forced, process_stopped: true}
   });
   if (snapshot)
      WBPPUtils.writeTextFileAtomically(output + "/job.json", JSON.stringify(result));
   return result;
};

GlassPanelAdapter.prototype.run = function() {
   const request = this.request();
   this.lastProducts = null;
   const execution = this.bridge("wbpp-independent-run", [], request, true);
   let cancellation = null, seenJob = false, jobSignalled = false, lastProgress = null, decisionError = null, forced = false;
   const handled = {};
   const cancel = function() {
      if (cancellation === null) {
         cancellation = new ElapsedTime();
         File.writeTextFile(execution.cancelPath, "");
      }
   };
   let monitor, result;
   try {
      monitor = new ExecutionMonitorDialog(false, cancel, []);
      monitor.show();
      while (execution.process.isRunning || execution.process.isStarting) {
         CoreApplication.processEvents();
         const snapshot = this.ownedSnapshot(request.output_dir);
         if (snapshot) {
            seenJob = true;
            const progress = snapshot.stages.length;
            if (progress !== lastProgress) {
               monitor.updateWithOperations(this.jobsInMonitor(snapshot));
               lastProgress = progress;
            }
            if (!cancellation && snapshot.status === "running") {
               try {
                  const decision = this.pendingDecision(request.output_dir, snapshot, handled);
                  if (decision) {
                     handled[decision.token] = true;
                     monitor.hide();
                     const selected = decision.kind === "frame_selection" ? this.reviewFrames(decision) :
                                      decision.kind === "ln_reference" ? this.reviewLN(decision, request.output_dir, execution.process) : null;
                     monitor.show();
                     if (selected === null)
                        cancel();
                     else
                        this.bridge("wbpp-independent-submit-decision", ["--out", request.output_dir],
                           {token: decision.token, job_id: decision.job_id, selected_source_ids: selected});
                  }
               } catch (error) {
                  decisionError = error;
                  cancel();
               }
            }
            if (cancellation && !jobSignalled && snapshot.status === "running") {
               // Decision waiters also observe the job's ordinary cancellation marker.
               const marker = request.output_dir + "/.glass-cancel-" + snapshot.job_id;
               if (!File.exists(marker))
                  File.writeTextFile(marker, "");
               jobSignalled = true;
            }
         }
         if (cancellation && cancellation.value >= (seenJob ? 10 : 2)) {
            this.stopExecution(execution.process);
            forced = true;
            break;
         }
         execution.process.waitForFinished(100);
      }
      result = cancellation && !File.exists(execution.path) ?
         this.cancelledExecutionResult(request.output_dir, forced) : this.readResponse(execution.path);
   } finally {
      if (monitor)
         monitor.hide();
      this.stopExecution(execution.process);
      this.removeBridgeFiles(execution);
   }
   this.lastResult = result;
   if (decisionError)
      throw decisionError;
   if (result.status !== "succeeded" && result.status !== "partial" && result.status !== "cancelled")
      throw new Error(result.error && result.error.message || "GLASS job failed.");
   if (result.status === "succeeded" || result.status === "partial") {
      this.lastProducts = this.bridge("wbpp-independent-products", ["--out", result.output_dir, "--export-final-fits"]);
      if (result.result && result.result.host_actions && result.result.host_actions.plate_solve)
         this.solveProducts(result, this.lastProducts);
   }
   if (seenJob)
      console.writeln("GLASS " + result.status + "   " + request.output_dir);
   return result;
};

GlassPanelAdapter.prototype.solverSeed = function(result, key, defaults) {
   const split = key.lastIndexOf(":"), id = key.slice(0, split), product = key.slice(split + 1);
   const rgb = result.rgb_combinations && result.rgb_combinations[id];
   const group = result.groups[id] || rgb && result.groups[rgb.groups.G];
   const reference = group && group.registration_reference;
   const selectedId = reference && reference.source_id || group && group.included_source_ids && group.included_source_ids[0];
   const row = Object.keys(this.frames).map(function(path) { return this.frames[path]; }, this)
      .find(function(item) { return item.source_id === selectedId; });
   const input = row && row.path || reference && !reference.source_id && reference.path;
   let source;
   if (!engine.imageSolverForceDefaults && input && File.exists(input)) {
      const info = WBPPUtils.keywords.readFileInfos(input, engine.imageProcessor.inputHints(), false);
      if (info.success)
         source = info;
   }
   const scale = group && group.astrometry;
   const factor = scale ? scale.relative_pixel_size / (/drizzle/.test(product) ? scale.drizzle_scale : 1) : 1;
   const pixel = (source && source.pixelSize || defaults.pixel) * factor;
   const focal = source && source.focalLength || defaults.focal;
   const epoch = source && source.observationDate ? source.timestamp / 86400000 + 2440587.5 : defaults.epoch;
   return {ra: source && source.centerRA !== null ? source.centerRA : defaults.ra,
           dec: source && source.centerDec !== null ? source.centerDec : defaults.dec,
           startTime: epoch, observationTime: epoch, focal: focal, xpixsz: pixel, useFocal: true,
           resolution: pixel / focal * 0.18 / Math.PI};
};

GlassPanelAdapter.prototype.solverCoordinates = function(window, solution) {
   const image = window.mainView.image;
   function sample(steps, staggered) {
      const points = [];
      for (let row = 0; row < steps; ++row)
         for (let column = 0; column < steps; ++column) {
            const x = (image.width - 1) * (column + (staggered ? 0.5 : 0)) / (staggered ? steps : steps - 1);
            const y = (image.height - 1) * (row + (staggered ? 0.5 : 0)) / (staggered ? steps : steps - 1);
            const sky = window.imageToCelestial(x + 0.5, y + 0.5);
            points.push([x, y, sky.x, sky.y]);
         }
      return points;
   }
   const keywords = [];
   solution.metadata.UpdateBasicKeywords(keywords);
   const observation = {};
   keywords.forEach(function(keyword) {
      observation[keyword.name] = keyword.isNumeric ? Number(keyword.value) : keyword.strippedValue;
   });
   return {fit: sample(41, false), verify: sample(48, true), observation: observation,
           reference_system: solution.metadata.referenceSystem};
};

GlassPanelAdapter.prototype.solveProducts = function(result, inventory) {
   const adapter = this;
   const solutions = {};
   let catalog = {catalogMode: CatalogMode.Online, catalog: "GaiaDR3",
                  vizierServer: "https://vizier.cfa.harvard.edu/"};
   if (typeof Gaia !== "undefined") {
      const local = new Gaia;
      local.command = "get-info";
      local.dataRelease = Gaia.DataRelease_BestAvailable;
      local.executeGlobal();
      if (local.isValid)
         catalog = {};
   }
   const defaults = {ra: engine.imageSolverRa, dec: engine.imageSolverDec, epoch: engine.imageSolverObservationTime,
                     focal: engine.imageSolverFocalLength, pixel: engine.imageSolverPixelSize};
   result.result.host_actions.plate_solve.forEach(function(key) {
      let window, input, seed;
      try {
         const products = inventory || adapter.bridge("wbpp-independent-products", ["--out", result.output_dir, "--export-fits", key]);
         const product = products.products[key];
         if (!product || !product.fits_path)
            throw new Error("No exported FITS image is available for " + key + ".");
         input = product.fits_path.replace(/\\/g, "/");
         const output = input.replace(/\.fits$/i, "_solved.fits");
         const windows = ImageWindow.open(input, "", "up-bottom", true);
         if (windows.length !== 1)
            throw new Error("ImageSolver could not open the GLASS master " + key + ".");
         window = windows[0];
         seed = adapter.solverSeed(result.result, key, defaults);
         const solved = engine.plateSolver.solveImage(window, catalog, seed);
         if (solved === undefined) {
            solutions[key] = {status: "failed", input: input, seed: seed};
            return;
         }
         const verified = adapter.bridge("wbpp-panel-write-wcs", [input, output], adapter.solverCoordinates(window, solved));
         const native = output.replace(/\.fits$/i, ".xisf");
         if (!window.saveAs(native, false, false, false, false, "properties fits-keywords"))
            throw new Error("ImageSolver could not save the native astrometric solution.");
         solutions[key] = Object.assign(verified, {input: input, seed: seed, native_path: native});
      } catch (error) {
         solutions[key] = {status: "failed", input: input, seed: seed, error: String(error)};
      } finally {
         if (window)
            window.forceClose();
      }
   });
   result.host_plate_solutions = solutions;
   const failed = Object.keys(solutions).filter(function(key) { return solutions[key].status === "failed"; });
   if (failed.length > 0) {
      result.status = "partial";
      console.warningln("ImageSolver failed for " + failed.join(", ") + ".");
   }
   File.writeTextFile(result.output_dir.replace(/\\/g, "/") + "/host_plate_solutions.json",
                      JSON.stringify(solutions, null, 2));
};

GlassPanelAdapter.prototype.openProduct = function(key, group) {
   if (!this.lastResult || !this.lastResult.output_dir)
      throw new Error("No GLASS result is available.");
   const args = ["--out", this.lastResult.output_dir, "--export-fits", key || "primary"];
   if (group)
      args.push("--group", group);
   const inventory = this.bridge("wbpp-independent-products", args);
   const product = inventory.products[!key || key === "primary" ? inventory.primary_output : key];
   if (!product || !product.fits_path)
      throw new Error("The selected GLASS image is unavailable.");
   const name = !key || key === "primary" ? inventory.primary_output : key;
   const solution = this.lastResult.host_plate_solutions && this.lastResult.host_plate_solutions[name];
   const windows = this.showProduct(product, solution);
   console.writeln("GLASS master: " + (solution && solution.path || product.fits_path));
   return windows;
};

GlassPanelAdapter.prototype.showProduct = function(product, solution) {
   const path = solution && (solution.native_path || solution.path) || product.fits_path;
   const windows = ImageWindow.open(path, "", "up-bottom only-first-image", true);
   if (windows.length === 0)
      throw new Error("PixInsight did not open the exported FITS image.");
   windows.forEach(function(window) { window.show(); });
   return windows;
};

GlassPanelAdapter.prototype.openFinalProducts = function() {
   const inventory = this.lastProducts;
   if (!inventory)
      return;
   const primary = inventory.primary_output;
   const solutions = this.lastResult.host_plate_solutions || {};
   const groups = new Map();
   const adapter = this;
   inventory.final_products.forEach(function(key) {
      const product = inventory.products[key];
      const solution = solutions[key];
      if (!product.fits_path) {
         const error = inventory.export_errors[key];
         console.warningln("GLASS [" + key + "] " + (error ? error.message : "FITS export unavailable") +
                           "   " + product.path);
         return;
      }
      console.writeln("GLASS [" + key + "]: " + (solution && solution.path || product.fits_path));
      if (key.startsWith("master:"))
         return;
      const separator = key.lastIndexOf(":"), name = key.slice(separator + 1);
      const channel = /^[rgb]_/.test(name) ? name.charAt(0) : "";
      const group = key.slice(0, separator + 1) + channel;
      const previous = groups.get(group);
      if (!previous || key === primary || previous !== primary && name.endsWith("drizzle_pixels"))
         groups.set(group, key);
   });
   const preferred = Array.from(groups.values());
   const order = preferred.indexOf(primary) >= 0 ? [primary].concat(preferred.filter(function(key) { return key !== primary; })) : preferred;
   order.slice(0, 6).forEach(function(key) {
      try {
         adapter.showProduct(inventory.products[key], solutions[key]);
      } catch (error) {
         console.warningln("GLASS could not open " + key + ": " + String(error));
      }
   });
};

GlassPanelAdapter.prototype.bind = function() {
   const adapter = this;
   this.schema = this.bridge("wbpp-independent-schema");
   engine.addFile = function(path, type, filter, binning, exposure) {
      return adapter.addFile(path, type, filter, binning, exposure);
   };
   engine.rebuild = function() { adapter.rebuild(); adapter.refreshPipeline(); };
   engine.diagnosticsManager.runDiagnostics = function() { return adapter.diagnostics(); };
   function guard() {
      throw new Error("The installed WBPP processing pipeline is outside the GLASS job.");
   }
   engine.pipelineManager.buildExecutionPipeline = function() { adapter.refreshPipeline(); };
   engine.executionCache.reset = function() {
      adapter.bridge("wbpp-panel-purge-cache");
      adapter.lastPipelineKey = null;
   };
   engine.executionCache.size = function() {
      return adapter.bridge("wbpp-panel-cache-size").bytes;
   };
   engine.pipelineManager.initializeExecution = guard;
   engine.pipelineManager.runPipeline = guard;
   engine.pipelineManager.postExecutionActions = guard;
};

function glassPanelMain(configuration) {
   CoreApplication.ensureMinimumVersion(1, 9, 5);
   if (BPP.Version.WBPP_VERSION !== "3.1.2")
      throw new Error("GLASS currently uses the installed WBPP 3.1.2 panel.");
   engine.id = "GLASS";
   engine.title = "GLASS — " + BPP.Version.WBPP_TITLE;
   engine.version = BPP.Version.WBPP_VERSION;
   engine.fastMode = false;
   engine.loadSettingsKeyBase = configuration.settingsKeyBase || "GLASS";
   engine.saveSettingsKeyBase = engine.loadSettingsKeyBase;
   engine.parametersManager.setDefaultParameters();
   const adapter = new GlassPanelAdapter(configuration);
   adapter.bind();
   const originalCachePath = WBPPUtils.cacheFName;
   const settingsCache = configuration.controlRoot + "/panel-settings.cache";
   if (!File.directoryExists(configuration.controlRoot))
      File.createDirectory(configuration.controlRoot, true);
   if (!File.exists(settingsCache))
      File.writeTextFile(settingsCache, "");
   WBPPUtils.cacheFName = function() { return settingsCache; };
   try {
      engine.parametersManager.importParameters();
      adapter.restoreFileList();
      for (;;) {
         const dialog = new StackDialog();
         adapter.bindInstance(dialog);
         dialog.updateControls();
         if (!dialog.execute())
            return;
         try {
            engine.diagnosticsManager.runDiagnostics();
            if (!engine.diagnosticsManager.hasDiagnosticMessages() ||
                engine.diagnosticsManager.showDiagnosticMessages(true)) {
               adapter.run();
               adapter.openFinalProducts();
            }
         } catch (error) {
            engine.diagnosticMessages = [DiagnosticsManager.errorPrefix + adapter.escape(error.message) + DiagnosticsManager.errorPostfix];
            engine.diagnosticsManager.showDiagnosticMessages();
         } finally {
            engine.diagnosticsManager.clearDiagnosticMessages();
         }
      }
   } finally {
      try {
         Settings.write(adapter.frameSettingsKey, DataType.String,
                        JSON.stringify(engine.saveFrameGroups ? adapter.fileListState() : []));
         if (!File.directoryExists(configuration.controlRoot))
            File.createDirectory(configuration.controlRoot, true);
         engine.parametersManager.saveSettings();
      } finally {
         WBPPUtils.cacheFName = originalCachePath;
      }
   }
}
