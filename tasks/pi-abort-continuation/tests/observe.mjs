// Provider boundary only. Agent, queueing, dispatch and settlement are real.
import { Agent } from "./packages/agent/src/index.ts";
import { EventStream } from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";

function users(messages) {
  return messages.filter(m => m.role === "user").map(m =>
    typeof m.content === "string" ? m.content : m.content.map(c => c.text).join(""));
}

async function exercise({key, at, tools, steering, follow, clear, extra, mode, resume, abort}) {
  const entered = Promise.withResolvers();
  const release = Promise.withResolvers();
  const bothRunning = Promise.withResolvers();
  const committed = Promise.withResolvers();
  let held = false, queuedAtBarrier;
  const requests = [], effects = [], events = [], delivered = [];
  const pause = async phase => {
    if (at === phase && !held) {
      held = true;
      entered.resolve();
      await release.promise;
    }
  };
  const calls = Array.from({length:tools}, (_, i) => ({
    type:"toolCall", name:"append", id:key + i, arguments:{value:key + i}
  }));
  const agent = new Agent({
    steeringMode:mode, followUpMode:mode, toolExecution:"parallel",
    initialState:{tools:[{
      name:"append", label:"Append", description:"Append a record",
      parameters:Type.Object({value:Type.String()}),
      execute:async (id, {value}) => {
        effects.push(value);
        if (tools === 2 && id === calls[0].id) await bothRunning.promise;
        if (tools === 2 && id === calls[1].id) {
          bothRunning.resolve();
          await committed.promise;
          await pause("parallel");
        }
        return {content:[{type:"text",text:value}], details:{}};
      }
    }]},
    async prepareNextTurnWithContext() { await pause("prepare"); },
    async shouldStopAfterTurn() { await pause("stop"); return false; },
    streamFn(model, context) {
      requests.push(users(context.messages));
      if (requests.length > 12) throw Error("runaway continuation");
      const use = tools && requests.length === 1;
      const message = {
        role:"assistant", api:model.api, provider:model.provider, model:model.id,
        content:use ? calls : [{type:"text", text:key}],
        stopReason:use ? "toolUse" : "stop", timestamp:Date.now(),
        usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,
          cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}
      };
      const stream = new EventStream(e => e.type === "done", e => e.message);
      void (async () => {
        await pause(requests.length === 2 ? "second" : "response");
        stream.push({type:"done", reason:message.stopReason, message});
      })();
      return stream;
    }
  });
  const user = content => ({role:"user",content,timestamp:Date.now()});
  agent.subscribe(async event => {
    events.push(event.type);
    if (event.type === "message_end") delivered.push(...users([event.message]));
    if (event.type === "tool_execution_end" && event.toolCallId === calls[0]?.id)
      committed.resolve();
    if (event.type === "turn_end") await pause("turn");
  });
  // Enqueue after the initial steering poll, before the selected response finishes.
  const stream = agent.streamFunction;
  agent.streamFunction = (...args) => {
    if (requests.length === (at === "second" ? 1 : 0)) {
      for (const text of steering) agent.steer(user(text));
      for (const text of follow) agent.followUp(user(text));
    }
    return stream(...args);
  };
  const view = () => ({
    requests:[...requests], effects:[...effects], delivered:[...delivered],
    users:users(agent.state.messages), queued:agent.hasQueuedMessages(),
    results:agent.state.messages.filter(m => m.role === "toolResult")
      .map(m => [m.toolCallId, m.isError, m.content[0]?.text]),
    events:[...events], idle:!agent.state.isStreaming && !agent.signal && !agent.state.pendingToolCalls.size
  });
  const run = agent.prompt(key);
  if (at) {
    await Promise.race([entered.promise, run]);
    if (held) {
      queuedAtBarrier = agent.hasQueuedMessages();
      if (abort) agent.abort();
      if (clear === "all") agent.clearAllQueues();
      if (clear === "steer") agent.clearSteeringQueue();
      if (clear === "follow") agent.clearFollowUpQueue();
      if (extra) agent.steer(user(extra));
      release.resolve();
    }
  }
  await run;
  await agent.waitForIdle();
  const before = view();
  if (resume && (before.queued || agent.state.messages.at(-1)?.role === "toolResult")) {
    agent.abort(); // late stop while idle
    await agent.continue();
    await agent.waitForIdle();
  }
  return {key,held,queuedAtBarrier,before,after:view()};
}

let input = "";
for await (const chunk of process.stdin) input += chunk;
for (const scenario of JSON.parse(input)) {
  try {
    console.log(JSON.stringify(await exercise(scenario)));
  } catch (error) {
    console.log(JSON.stringify({key:scenario.key, error:String(error)}));
  }
}
