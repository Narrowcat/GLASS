const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const panel = fs.readFileSync(path.join(__dirname, "../pixinsight/glass_wbpp_panel.js"), "utf8");
const state = "C:/fixture/.glass-state";
const output = "C:/fixture/job";
const uuid = "33333333-3333-3333-3333-333333333333";

function panelContext() {
   const messages = [];
   const context = vm.createContext({console: {
      writeln: line => messages.push(line), warningln: line => messages.push(line)
   }});
   vm.runInContext(panel, context);
   return {context, messages, adapter: vm.runInContext("new GlassPanelAdapter({controlRoot: '" + state + "', python: 'owned-python', bridge: 'bridge.py'})", context)};
}

test("panel sends final checkpoint policy from the original Run parameters", () => {
   const {context, adapter} = panelContext();
   context.BPP = {GroupingMode: {POST: 2}};
   context.File = {directoryExists: () => true};
   context.engine = {outputDirectory: "C:/fixture", groupsManager: {groupsForMode: () => []},
      parametersManager: {exportParameters: () => '{"data":{"integrate":false}}'}};
   adapter.schema = {properties: {wbpp_parameters: {properties: {integrate: {}}}}};
   adapter.editableFrames = () => [{source_id: "F1", path: "C:/fixture/input.fits", metadata: {}}];
   adapter.groupingKeywords = () => "";
   adapter.groupOverrides = () => [];
   adapter.fitsOrientation = () => 1;
   const request = adapter.request();
   assert.equal(request.options.checkpoint_policy, "final");
   assert.equal(request.wbpp_parameters.integrate, false);
});

test("panel lists all FITS images and limits native windows while preferring the primary and Drizzle", () => {
   const {context, messages, adapter} = panelContext();
   const opened = [];
   context.ImageWindow = {open: file => [{show: () => opened.push(file)}]};
   const productKeys = ["L:POST:pixels", "L:POST:drizzle_pixels", "R:POST:pixels", "G:POST:pixels",
      "B:POST:pixels", "RGB-1:pixels", "other:POST:r_pixels", "other:POST:g_pixels", "master:bias"];
   const products = Object.fromEntries(productKeys.map((key, index) => [key, {fits_path: `C:/fixture/${index}.fits`}]));
   adapter.lastProducts = {primary_output: "RGB-1:pixels", final_products: productKeys, products, export_errors: {}};
   adapter.lastResult = {host_plate_solutions: {"RGB-1:pixels": {path: "C:/fixture/solved.fits", native_path: "C:/fixture/solved.xisf"}}};
   adapter.openFinalProducts();
   assert.deepEqual(opened, ["C:/fixture/solved.xisf", products["L:POST:drizzle_pixels"].fits_path,
      products["R:POST:pixels"].fits_path, products["G:POST:pixels"].fits_path,
      products["B:POST:pixels"].fits_path, products["other:POST:r_pixels"].fits_path]);
   for (const key of productKeys)
      assert.ok(messages.includes("GLASS [" + key + "]: " + (key === "RGB-1:pixels" ? "C:/fixture/solved.fits" : products[key].fits_path)));
});

test("panel recreates the state directory before opening its native settings cache", () => {
   const {context} = panelContext();
   let exists = false;
   const files = new Map();
   context.BPP = {Version: {WBPP_VERSION: "3.1.2", WBPP_TITLE: "WBPP"}};
   context.engine = {parametersManager: {setDefaultParameters() {}, importParameters() {}, saveSettings() {}}};
   context.CoreApplication = {ensureMinimumVersion() {}};
   context.WBPPUtils = {cacheFName: () => "/UNCHANGED"};
   context.Settings = {write() {}};
   context.DataType = {String: 0};
   context.File = {directoryExists: directory => directory === state && exists, exists: file => files.has(file),
      createDirectory(directory, parents) { assert.equal(directory, state); assert.ok(parents); exists = true; },
      writeTextFile(file, contents) { assert.ok(exists); files.set(file, contents); }};
   context.StackDialog = class { updateControls() {} execute() { return false; } };
   vm.runInContext(`
      GlassPanelAdapter.prototype.bind = function() {};
      GlassPanelAdapter.prototype.restoreFileList = function() {};
      GlassPanelAdapter.prototype.bindInstance = function() {};
      glassPanelMain({controlRoot: '${state}'});
   `, context);
   assert.equal(files.get(state + "/panel-settings.cache"), "");
   assert.equal(context.WBPPUtils.cacheFName(), "/UNCHANGED");
});

function runCancellation({snapshot, starting, cooperate} = {}) {
   const {context, adapter} = panelContext();
   const files = new Map();
   let worker, clock = 0, cancel, requestPath, replyPath, stopAt;
   const treeStops = [];
   context.CoreApplication = {platform: "Windows", processEvents() {
      clock += .25;
      assert.ok(clock < 20, "The panel must exit the cancellation loop");
      if (clock === .25)
         cancel();
   }};
   context.ElapsedTime = class {
      constructor() { this.start = clock; }
      get value() { return clock - this.start; }
   };
   context.File = {directoryExists: () => true, exists: file => files.has(file),
      extractNameAndExtension: file => file.split("/").pop(),
      readTextFile: file => files.get(file), writeTextFile: (file, value) => files.set(file, value),
      remove: file => { files.delete(file); }};
   context.FileFind = class {
      begin(pattern) {
         const prefix = pattern.split("*")[0];
         this.names = Array.from(files.keys()).filter(name => name.startsWith(prefix) && name.endsWith(".tmp"));
         return this.next();
      }
      next() { this.name = (this.names.shift() || "").split("/").pop(); return !!this.name; }
      get isFile() { return true; }
      end() {}
   };
   context.WBPPUtils = {writeTextFileAtomically: context.File.writeTextFile};
   context.ExecutionMonitorDialog = class {
      constructor(_, onCancel) { cancel = onCancel; }
      show() {} hide() {} updateWithOperations() {}
   };
   context.ExternalProcess = class {
      start(program, arguments_) {
         if (program === "taskkill.exe") {
            treeStops.push(arguments_.slice());
            stopAt = clock;
            worker.isRunning = false;
            this.exitCode = 0;
            return;
         }
         worker = this;
         this.isStarting = !!starting;
         this.isRunning = !starting;
         this.pid = starting ? 0n : 456n;
         replyPath = arguments_[3];
         requestPath = arguments_.at(-1);
         files.set(replyPath.replace(".response.json", ".effective-request.json"), "{}");
         files.set(state + "/." + replyPath.split("/").pop() + ".dead.tmp", "{}");
         if (snapshot)
            files.set(output + "/job.json", JSON.stringify({output_dir: output, job_id: uuid, status: "running", stages: []}));
      }
      kill() { stopAt = clock; this.isStarting = this.isRunning = false; }
      waitForFinished() {
         if (this === worker && cooperate && files.has(replyPath.replace(".response.json", ".cancel"))) {
            files.set(replyPath, JSON.stringify({status: "cancelled", output_dir: output,
               cancellation_cleanup: {worker_started: false}}));
            this.isRunning = false;
         }
         return !this.isRunning && !this.isStarting;
      }
   };
   adapter.request = () => ({output_dir: output});
   const result = adapter.run();
   assert.equal(result.status, "cancelled");
   assert.ok(!files.has(requestPath));
   assert.equal(Array.from(files.keys()).filter(file => file.startsWith(state)).length, 0);
   assert.ok(!worker.isRunning && !worker.isStarting);
   return {result, files, treeStops, stopAt};
}

test("Cancel before job.json terminates only the owned Windows tree after the startup grace", () => {
   const run = runCancellation();
   assert.deepEqual(JSON.parse(JSON.stringify(run.treeStops)), [["/PID", "456", "/T", "/F"]]);
   assert.equal(run.result.cancellation_cleanup.forced, true);
   assert.ok(run.stopAt >= 2 && run.stopAt < 3);
   assert.ok(!run.files.has(output + "/job.json"));
});

test("Cancel can stop a still-starting process before a PID is assigned", () => {
   const run = runCancellation({starting: true});
   assert.equal(run.treeStops.length, 0);
   assert.equal(run.result.cancellation_cleanup.process_stopped, true);
   assert.ok(run.stopAt >= 2 && run.stopAt < 3);
});

test("Cancel after job.json gives cooperative cleanup time and marks a forced terminal state", () => {
   const run = runCancellation({snapshot: true});
   assert.equal(run.treeStops.length, 1);
   assert.ok(run.stopAt >= 10 && run.stopAt < 11);
   const final = JSON.parse(run.files.get(output + "/job.json"));
   assert.equal(final.job_id, uuid);
   assert.equal(final.status, "cancelled");
   assert.equal(final.cancellation_cleanup.forced, true);
});

test("startup cancellation that the worker acknowledges leaves no forced stop or IPC files", () => {
   const run = runCancellation({cooperate: true});
   assert.equal(run.treeStops.length, 0);
   assert.equal(run.result.cancellation_cleanup.worker_started, false);
});
