import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "typescript";
const source=readFileSync(new URL("../src/workspaceApi.ts",import.meta.url),"utf8");
const js=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {api,ApiError}=await import("data:text/javascript;base64,"+Buffer.from(js).toString("base64"));
test("login and workspace query use the existing REST contracts",async()=>{
  const requests=[];globalThis.fetch=async(url,init)=>{requests.push({url,init});return new Response(JSON.stringify({access_token:"fake-test-token",result:{}}));};
  await api.login("test@example.com","test-password");
  await api.ask("fake-test-token","workspace-a","What is the policy?");
  assert.equal(requests[0].url,"/api/workspace/auth/login");
  assert.equal(requests[0].init.headers.get("Authorization"),null);
  assert.equal(requests[1].url,"/api/workspace/query");
  assert.equal(requests[1].init.headers.get("Authorization"),"Bearer fake-test-token");
  assert.deepEqual(JSON.parse(requests[1].init.body),{workspace_id:"workspace-a",query:"What is the policy?"});
  assert.equal(requests[1].init.cache,"no-store");
});
test("workspace scope is encoded and API permissions surface as errors",async()=>{
  globalThis.fetch=async(url)=>{assert.equal(url,"/api/workspace/documents?workspace_id=a%2Fb");return new Response(JSON.stringify({message:"No access"}),{status:403});};
  await assert.rejects(api.documents("test","a/b"),e=>e instanceof ApiError&&e.status===403);
});
test("document operations use exact methods and fields",async()=>{
  const requests=[];globalThis.fetch=async(url,init)=>{requests.push({url,init});return new Response("{}");};
  await api.upload("t","w",new File(["policy"],"policy.md"));
  await api.reindex("t","w","d");await api.remove("t","w","d");await api.extract("t","w","d");await api.job("t","w","j");
  assert.equal(requests[0].url,"/api/workspace/documents/upload?workspace_id=w");
  assert.equal(requests[0].init.body.get("file").type,"text/markdown");
  assert.equal(requests[0].init.headers.get("Content-Type"),null);
  assert.equal(requests[1].init.method,"POST");assert.equal(requests[2].init.method,"DELETE");
  assert.deepEqual(JSON.parse(requests[3].init.body),{workspace_id:"w",schema:"policy_facts"});
  assert.equal(requests[4].url,"/api/workspace/ingestions/j?workspace_id=w");
});
