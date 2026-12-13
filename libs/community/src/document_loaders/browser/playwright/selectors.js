// What Playwright's server does with a selector before the injected script
// queries it: `splitSelectorByFrame` (utils/isomorphic/selectorParser.ts) and
// `Selectors.parseSelector` (server/selectors.ts) of playwright-core 1.65.2,
// Copyright (c) Microsoft Corporation, Apache License 2.0 (see LICENSE and
// NOTICE). It runs in the scope of injected_script.js, whose
// `parseSelector`, `stringifySelector`, `visitAllSelectorParts`,
// `InvalidSelectorError` and `asLocator` it uses.
const __langchainSelectors = (() => {
  const builtinEngines = new Set([
    "css", "css:light", "xpath", "xpath:light", "_react", "_vue", "text", "text:light", "id", "id:light",
    "data-testid", "data-testid:light", "data-test-id", "data-test-id:light", "data-test", "data-test:light",
    "nth", "visible", "internal:control", "internal:has", "internal:has-not", "internal:has-text",
    "internal:has-not-text", "internal:and", "internal:or", "internal:chain", "role", "internal:attr",
    "internal:label", "internal:text", "internal:role", "internal:testid", "internal:describe", "aria-ref",
    "aria-template",
  ]);
  const builtinEnginesInMainWorld = new Set(["_react", "_vue"]);
  function splitSelectorByFrame(selectorText) {
    const selector = parseSelector(selectorText);
    const chunks = [];
    let chunk = {
      parts: []
    };
    let anyFrame = false;
    let chunkStartIndex = 0;
    for (let i = 0; i < selector.parts.length; ++i) {
      const part = selector.parts[i];
      if (part.name === "internal:control" && part.body === "any-frame") {
        if (i !== 0)
          throw new InvalidSelectorError(`"${part.body}" is only allowed as the first selector token, while parsing selector ${selectorText}`);
        anyFrame = true;
        chunkStartIndex = i + 1;
        continue;
      }
      if (part.name === "internal:control" && part.body === "enter-frame") {
        const lastPart2 = chunk.parts[chunk.parts.length - 1];
        if (!lastPart2 || lastPart2.name === "internal:control" && lastPart2.body === "enter-frame")
          throw new InvalidSelectorError("Selector cannot start with entering frame, select the iframe first");
        chunks.push(chunk);
        chunk = { parts: [] };
        chunkStartIndex = i + 1;
        continue;
      }
      if (selector.capture === i)
        chunk.capture = i - chunkStartIndex;
      chunk.parts.push(part);
    }
    if (!chunk.parts.length) {
      if (anyFrame && !chunks.length)
        throw new InvalidSelectorError(`Selector cannot be empty after frameLocator(), while parsing selector ${selectorText}`);
      throw new InvalidSelectorError(`Selector cannot end with entering frame, while parsing selector ${selectorText}`);
    }
    const lastPart = chunk.parts[chunk.parts.length - 1];
    if (lastPart.name === "internal:control" && lastPart.body === "enter-frame")
      throw new InvalidSelectorError(`Selector cannot end with entering frame, while parsing selector ${selectorText}`);
    chunks.push(chunk);
    if (typeof selector.capture === "number" && typeof chunks[chunks.length - 1].capture !== "number")
      throw new InvalidSelectorError(`Can not capture the selector before diving into the frame. Only use * after the last frame has been selected`);
    return { anyFrame, chunks };
  }
  // `Selectors.parseSelector` of a parsed chunk: `{parsed, world, strict}`.
  function parse(parsed, strict) {
    let needsMainWorld = false;
    visitAllSelectorParts(parsed, (part) => {
      const name = part.name;
      if (!builtinEngines.has(name))
        throw new InvalidSelectorError(`Unknown engine "${name}" while parsing selector ${stringifySelector(parsed)}`);
      if (builtinEnginesInMainWorld.has(name))
        needsMainWorld = true;
    });
    return { parsed, world: needsMainWorld ? "main" : "utility", strict };
  }
  // The start of `FrameSelectors.resolveFramesForSelector`: `{error}` with the
  // message of the server's error, or `{anyFrame, chunks}` with, for each
  // chunk, `{info}` or the `{error}` its parsing throws when the server comes
  // to it.
  function split(selector, strict) {
    try {
      const { anyFrame, chunks } = splitSelectorByFrame(selector);
      for (const chunk of chunks) {
        visitAllSelectorParts(chunk, (part, nested) => {
          if (nested && part.name === "internal:control" && part.body === "enter-frame") {
            const locator = asLocator("python", selector);
            throw new InvalidSelectorError(`Frame locators are not allowed inside composite locators, while querying "${locator}"`);
          }
          if (nested && part.name === "internal:control" && part.body === "any-frame") {
            const locator = asLocator("python", selector);
            throw new InvalidSelectorError(`frameLocator() is not allowed inside composite locators, while querying "${locator}"`);
          }
        });
      }
      return {
        anyFrame,
        chunks: chunks.map((chunk) => {
          try {
            return { info: parse(chunk, strict) };
          } catch (e) {
            return { error: e.message };
          }
        }),
      };
    } catch (e) {
      return { error: e.message };
    }
  }
  return {
    split,
    // The `info` of `css=frame,iframe`, which `_anyFrameCandidates` queries.
    frames: () => parse(parseSelector("css=frame,iframe"), false),
    stringify: (parsed) => stringifySelector(parsed),
    asLocator: (selector) => asLocator("python", selector),
  };
})();
