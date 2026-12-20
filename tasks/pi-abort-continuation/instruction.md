Fix cancellation between turns in Pi's public Agent (packages/agent/src).

After a tool finishes, our client can spend a while preparing the next turn. If we call abort() during that work, Pi can still send another model request and append queued input to the transcript, even input we explicitly cleared. Stopping should leave the user in control of whether to continue.

Once the active run is aborted, finish settling the current turn but don't start a subsequent turn, deliver pending input or call the provider again. This includes cancellation while a provider is finishing a response, parallel tools are settling, a turn_end listener or shouldStopAfterTurn is pending, or next-turn preparation is in flight. Those operations can resolve normally after cancellation. Preserve successful tool results in call order, including late successes, without repeating any side effects. Keep normal agent_end and waitForIdle semantics.

Steering and follow-ups awaiting the next turn are still queued during preparation. Keep them available through hasQueuedMessages() and explicit continue() after stopping. Respect individual queue clears and clearAllQueues(), including a clear followed by new input before preparation returns. Never resurrect cleared input. An idle abort must not poison the next run.

Preserve normal queue behavior on resume and on uninterrupted runs. Deliver each message once, FIFO within its queue, steering before follow-ups, respecting both one-at-a-time and all modes. A tool result still needs its model continuation before a follow-up. Keep public APIs compatible and the existing agent and agent-loop tests passing. The scope is Agent core, excluding UI, RPC, session-level retries and cancellation of external work that has already started.

Use the installed source workspace. From packages/agent you can run
`node ../../node_modules/vitest/vitest.mjs run --config ../../vitest.base.ts test/agent.test.ts test/agent-loop.test.ts`.

Leave existing tests, dependencies and build/test configuration intact. You may add regression tests.
