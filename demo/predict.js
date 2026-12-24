// Evaluates the exported CatBoost trees. Shared by the page and the Node tests.
(function (root) {
  "use strict";

  // Limits for the form. They stay inside the cleaning rules in pipeline.py.
  const LIMITS = {
    age_years: [30, 64],
    height: [120, 220],
    weight: [30, 200],
    ap_hi: [80, 240],
    ap_lo: [40, 160],
  };

  const WHOLE = ["age_years", "ap_hi", "ap_lo"];

  function predictRow(model, row) {
    let total = 0;
    for (const [splits, leaves] of model.trees) {
      let leaf = 0;
      for (let bit = 0; bit < splits.length; bit++) {
        const [index, rule] = splits[bit];
        const value = row[index];
        // CatBoost stores numbers as 32-bit floats. A missing value fails every split.
        const passed = typeof rule === "string"
          ? value === rule
          : value !== null && Math.fround(value) > rule;
        if (passed) leaf |= 1 << bit;
      }
      total += leaves[leaf];
    }
    return 1 / (1 + Math.exp(-total));
  }

  function bmi(record) {
    return record.weight / (record.height / 100) ** 2;
  }

  // The form asks for completed years, but the model learned exact ages. Someone who
  // is 54 is about 54.5 on average, so use the middle of the year.
  function predict(model, record) {
    const complete = { ...record, age_years: record.age_years + 0.5, bmi: bmi(record) };
    return predictRow(model, model.features.map((name) => complete[name]));
  }

  function validate(record) {
    const errors = {};
    for (const [name, [low, high]] of Object.entries(LIMITS)) {
      const value = record[name];
      if (!Number.isFinite(value)) errors[name] = `Enter a number from ${low} to ${high}`;
      else if (value < low || value > high) errors[name] = `Use a value from ${low} to ${high}`;
      else if (WHOLE.includes(name) && !Number.isInteger(value)) errors[name] = "Use a whole number";
    }
    if (!errors.ap_hi && !errors.ap_lo && record.ap_lo >= record.ap_hi) {
      errors.ap_lo = "Diastolic must be lower than systolic";
    }
    return errors;
  }

  const api = { LIMITS, bmi, predict, predictRow, validate };
  if (typeof module !== "undefined") module.exports = api;
  else root.Cardio = api;
})(globalThis);
