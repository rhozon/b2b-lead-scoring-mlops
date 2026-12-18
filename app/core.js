/* The calculations that run live on the page. tests/test_app.py checks each against its Python twin:
   holdoutWeeks against leadflow.holdout.power_duration, interpPolicy against leadflow.export.interp_policy. */
(function (glob) {
  'use strict';

  function clip(x, lo, hi) { return Math.min(Math.max(x, lo), hi); }

  // Weeks until a holdout share h of the weekly list of k accounts detects an absolute lift `effect`
  // on a conversion with control rate `base`, plus the weeks the outcome takes to mature. z is
  // z(1 - alpha/2) + z(power), computed in Python and shipped in data.json.
  function holdoutWeeks(effect, h, base, cycleDays, k, z) {
    var p0 = base, p1 = base + effect;
    var perWeek = p1 * (1 - p1) / ((1 - h) * k) + p0 * (1 - p0) / (h * k);
    var enroll = Math.ceil(Math.pow(z, 2) * perWeek / Math.pow(effect, 2));
    return { weeks_enrolling: enroll, weeks_to_80pct: enroll + Math.ceil(cycleDays / 7),
      n_control: Math.trunc(enroll * h * k), n_called: Math.trunc(enroll * (1 - h) * k) };
  }

  // Estimated and true incremental ARR of a routing rule at capacity k (linear between grid points,
  // flat outside them) for the grid's exploration share nearest to `explore`.
  function interpPolicy(routing, policy, k, explore) {
    var ks = routing.k, es = routing.explore, j = 0, best = Infinity;
    for (var i = 0; i < es.length; i++) {
      var d = Math.abs(es[i] - explore);
      if (d < best) { best = d; j = i; }
    }
    var p = routing.policies[policy], out = {};
    ['estimated', 'truth_inc_arr'].forEach(function (name) {
      var fp = p[name].map(function (row) { return row[j]; });
      var n = ks.length, v;
      if (k <= ks[0]) v = fp[0];
      else if (k >= ks[n - 1]) v = fp[n - 1];
      else {
        var s = 0;
        while (k >= ks[s + 1]) s++;
        var slope = (fp[s + 1] - fp[s]) / (ks[s + 1] - ks[s]);
        v = slope * (k - ks[s]) + fp[s];
      }
      out[name] = v;
    });
    return out;
  }

  // A slider value on its grid: inside the edges and on a step; anything not finite goes to the low edge.
  function clampToGrid(grid, axis, x) {
    var g = grid[axis], lo = g[0], hi = g[1], step = g[2];
    if (typeof x !== 'number' || !isFinite(x)) return lo;
    var v = lo + Math.round((clip(x, lo, hi) - lo) / step) * step;
    return Number(Math.min(v, hi).toFixed(10));
  }

  var api = { holdoutWeeks: holdoutWeeks, interpPolicy: interpPolicy, clampToGrid: clampToGrid };
  glob.LSM = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
