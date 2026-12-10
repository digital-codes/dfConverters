import { defineConfig } from 'vitest/config'

// Node-side (jsdom) config for the environment-independent subset of the
// converter tests (tensor round-trip, guards, channel mapping). The default
// vitest.config.ts runs the full suite (incl. image blob decoding) in a
// real browser via webdriverio.
export default defineConfig({
  test: {
    globals: true,
    environment: 'jsdom',
    include: ["**/phase02.test.ts"],
  },
})
