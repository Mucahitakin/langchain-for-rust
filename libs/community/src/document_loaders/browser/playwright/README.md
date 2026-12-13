# Playwright's page scripts

The browser loaders run these scripts in the page, as Playwright does, so that
selectors, visibility and restored storage behave as in Python's Playwright.

- `injected_script.js`: `InjectedScript` (selector engines, element states,
  locator texts).
- `storage_script.js`: `StorageScript` (restoring `localStorage`, IndexedDB
  and OPFS from a `storage_state`).

Both are the generated sources `injectedScriptSource.ts` and
`storageScriptSource.ts` of playwright-core 1.65.2 (the driver of the Python
package `playwright` 1.65), unchanged. `selectors.js` holds the parts of
Playwright's server that handle a selector before these scripts query it.

Copyright (c) Microsoft Corporation, under the Apache License 2.0: see
`LICENSE` and `NOTICE`.
