// The worker of examples/worker.html: bitgpu's engine, chat layer, vision encoder and model cache
// run here, off the page's main thread, and serveWorker() answers the page's bitgpu/worker client.
// A text-only worker without caching is the first import and the call; createVision and
// openModelCache are passed in because the page offers pictures and keeps the model files.
// The package is pinned to the same release as the page's imports: the two sides must be the
// same bitgpu version (the client refuses a worker that speaks another protocol).
import { serveWorker } from 'https://esm.sh/bitgpu@0.30.0/worker/host'
import { createVision } from 'https://esm.sh/bitgpu@0.30.0/vision'
import { openModelCache } from 'https://esm.sh/bitgpu@0.30.0/cache'

serveWorker({ vision: createVision, cache: openModelCache })
