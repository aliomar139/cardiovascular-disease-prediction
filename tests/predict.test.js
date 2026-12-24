const assert = require("node:assert/strict");
const test = require("node:test");
require("../demo/data/model.js");
require("../demo/data/results.js");
const { predict, predictRow, validate } = require("../demo/predict.js");
const fixture = require("./fixtures/parity.json");

const model = globalThis.CARDIO_MODEL;
const results = globalThis.CARDIO_RESULTS;
const record = {
  age_years: 52, gender: "1", height: 165, weight: 72, ap_hi: 130, ap_lo: 80,
  cholesterol: 1, gluc: 1, smoke: "0", alco: "0", active: "1",
};

test("matches Python CatBoost on made-up records", () => {
  assert.deepEqual(model.features, fixture.features);
  assert.equal(fixture.rows.length, 400);
  fixture.rows.forEach((row, index) => {
    const difference = Math.abs(predictRow(model, row) - fixture.expected[index]);
    assert.ok(difference < 1e-12, `record ${index} differs by ${difference}`);
  });
});

test("calculates BMI and uses the middle of the age year", () => {
  const row = [52.5, 165, 72, 130, 80, 72 / 1.65 ** 2, 1, 1, "1", "0", "0", "1"];
  assert.equal(predict(model, record), predictRow(model, row));
});

test("accepts a valid record and rejects impossible ones", () => {
  assert.deepEqual(validate(record), {});
  assert.deepEqual(Object.keys(validate({ ...record, ap_lo: 130 })), ["ap_lo"]);
  assert.deepEqual(Object.keys(validate({ ...record, age_years: 20 })), ["age_years"]);
  assert.deepEqual(Object.keys(validate({ ...record, height: NaN })), ["height"]);
  assert.deepEqual(Object.keys(validate({ ...record, ap_hi: 120.5 })), ["ap_hi"]);
  assert.deepEqual(validate({ ...record, weight: 72.5 }), {});
});

test("cut-off counts cover the test set and never rise", () => {
  const { thresholds, positives, negatives, test_rows: rows } = results;
  assert.equal(positives + negatives, rows);
  assert.deepEqual(thresholds[0], [positives, negatives]);
  for (let i = 1; i < thresholds.length; i++) {
    assert.ok(thresholds[i][0] <= thresholds[i - 1][0] && thresholds[i][1] <= thresholds[i - 1][1]);
  }
});
