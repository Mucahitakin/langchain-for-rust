# Vendored genai-prices data

Pricing catalog used by `cost_tracking` (Python's `genai-prices`, which the
Python `deepagents_code` package pins at `>=0.3.0,<0.4.0`; `uv.lock` resolves
0.3.0).

- Source: `genai-prices` 0.3.0 from PyPI,
  `genai_prices-0.3.0-py3-none-any.whl`, sha256
  `f0a70d1116f6ec0df62986daa6f0323ba72e0f7cd6fb6877d9f08855df39475e`.
- Upstream: <https://github.com/pydantic/genai-prices> (MIT, see `LICENSE`).
- `data.json` is `genai_prices/data.py` (sha256
  `981e7205ce2cdbf9f4747be1b01387c56b6f5930605c658d8a76caa7891156a0`)
  converted to the raw provider-array schema of upstream's
  `prices/new_data/v2/data.json` (the payload the hourly refresh fetches):
  constructor keyword arguments become object keys, `or_`/`and_` become
  `or`/`and`, dates become `YYYY-MM-DD` and UTC times `HH:MM:SSZ`.
  `Decimal`s become JSON strings with the same digits (upstream's file has
  JSON numbers; genai-prices reads either, and strings keep every digit).
  sha256 `e92599b2cb6cce2588df495b288d21488ddd63f64bc3973a7827361c096f610c`.
- `units.json` is `genai_prices/data_units.py` (sha256
  `851aab9dbe192dab7b4fe4721015c2feef25073236d2f2e1c2ab7d1288e53120`)
  converted the same way (it has no decimals). sha256
  `16e5d31ea821ecec803e21e9c25c2e76a3e4765dd573850f230aea6cd6628c35`.

The conversion parsed the Python sources with `ast` without importing them.
Do not edit these files by hand; regenerate them from a newer release.
