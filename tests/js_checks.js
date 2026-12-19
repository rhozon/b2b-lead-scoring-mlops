/* Renders app/sim.js against a data.json without a browser: a small DOM stand-in and a Chart
   stand-in whose options behave like Chart.js's resolver (reading a nested option returns a proxy;
   storing that proxy back into the options makes Chart.js recurse on the next update, so the
   stand-in throws there). Opens every tab, fires every control once, and reports exceptions and
   text that should never reach the page (NaN, undefined, [object Object]).

     node tests/js_checks.js app/core.js app/sim.js data.json [pt]

   Prints one JSON line: {"tabs": n, "panes_drawn": n, "errors": [...], "bad": [...], "chars": n}. */
'use strict';
var fs = require('fs');
var vm = require('vm');
var args = process.argv.slice(2);
var core = args[0], sim = args[1], data = JSON.parse(fs.readFileSync(args[2], 'utf8')), pt = args[3] === 'pt';
var errors = [];

function Node(tag) {
  this.tagName = tag; this.children = []; this.style = {}; this.attrs = {}; this._html = ''; this._text = '';
  this.className = ''; this.value = ''; this.title = '';
}
Node.prototype.appendChild = function (c) { this.children.push(c); c.parent = this; return c; };
Node.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
Node.prototype.getAttribute = function (k) { return k in this.attrs ? this.attrs[k] : null; };
Object.defineProperty(Node.prototype, 'firstChild', { get: function () { return this.children[0] || null; } });
Object.defineProperty(Node.prototype, 'innerHTML', {
  get: function () { return this._html + this.children.map(function (c) { return c.innerHTML || c.textContent || ''; }).join(''); },
  set: function (v) { this._html = String(v); this.children = []; }
});
Object.defineProperty(Node.prototype, 'textContent', {
  get: function () { return this._text; },
  set: function (v) { this._text = String(v); this.children = []; this._html = ''; }
});

var RESOLVED = Symbol('resolved');
function resolver(target) {
  return new Proxy(target, {
    get: function (t, k) {
      if (k === RESOLVED) return true;
      var v = t[k];
      return v && typeof v === 'object' && !Array.isArray(v) ? resolver(v) : v;
    }
  });
}
function Chart(canvas, cfg) {
  this.canvas = canvas; this.config = cfg; this.data = cfg.data || { datasets: [] };
  this._raw = cfg.options || {}; this.options = resolver(this._raw); this.update();
}
Chart.prototype.update = function () {
  (function scan(o, path, seen) {
    Object.keys(o).forEach(function (k) {
      var v = o[k];
      if (!v || typeof v !== 'object') return;
      if (v[RESOLVED]) throw new Error('Recursion detected: a resolved option was stored back at ' + path + k);
      if (seen.indexOf(v) < 0) { seen.push(v); scan(v, path + k + '.', seen); }
    });
  })(this._raw, 'options.', []);
};
Chart.prototype.resize = function () { this.update(); };
Chart.prototype.destroy = function () {};

var root = new Node('div');
root.setAttribute('data-src', 'data.json');
var sandbox = {
  console: console,
  document: {
    documentElement: { lang: pt ? 'pt-BR' : 'en' },
    getElementById: function (id) { return id === 'lsm-app' ? root : null; },
    createElement: function (tag) { return new Node(tag); },
    createTextNode: function (t) { var n = new Node('#text'); n._text = String(t); return n; }
  },
  location: { search: pt ? '?lang=pt' : '' },
  fetch: function () { return Promise.resolve({ ok: true, json: function () { return Promise.resolve(data); } }); },
  Date: Date, Math: Math, JSON: JSON, Number: Number, String: String, Object: Object, Array: Array, isFinite: isFinite,
  Promise: Promise, Error: Error, Infinity: Infinity, Chart: Chart
};
sandbox.window = sandbox; sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(core, 'utf8'), sandbox, { filename: core });
vm.runInContext(fs.readFileSync(sim, 'utf8'), sandbox, { filename: sim });

function walk(n, f) { f(n); n.children.forEach(function (c) { walk(c, f); }); }
function fire(n) {
  ['onclick', 'oninput', 'onchange'].forEach(function (h) {
    if (typeof n[h] === 'function') {
      try {
        if (n.tagName === 'input' && n.type === 'range') n.value = n.max;
        n[h]();
      } catch (e) { errors.push(h + ' on ' + n.tagName + ': ' + e.message); }
    }
  });
}

setTimeout(function () {
  var bar = root.children[0], tabs = bar ? bar.children.length : 0;
  try { if (bar) bar.children.forEach(function (b) { b.onclick(); }); } catch (e) { errors.push('tab: ' + e.message); }
  var controls = [];
  walk(root, function (n) { if (n.onclick || n.oninput || n.onchange) controls.push(n); });
  controls.forEach(function (n) { if (!bar || bar.children.indexOf(n) < 0) fire(n); });
  var text = root.innerHTML, bad = [];
  [/NaN/, /undefined/, /\[object Object\]/, /Infinity/].forEach(function (re) {
    var m = text.match(new RegExp('.{0,60}' + re.source + '.{0,60}', 'g'));
    if (m) bad = bad.concat(m.slice(0, 3));
  });
  var drawn = root.children.slice(1).filter(function (p) { return p.children.length > 0; }).length;
  process.stdout.write(JSON.stringify({ tabs: tabs, panes_drawn: drawn, errors: errors, bad: bad, chars: text.length }) + '\n');
}, 50);
