"""AgentCore Runtime entrypoint; enforce AWS-side auth and IAM before public use."""

from agent import invoke
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()


@app.entrypoint
def agent_invocation(payload, context):
    return invoke(payload)


if __name__ == "__main__":
    app.run()
