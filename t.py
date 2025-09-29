from langfuse import Langfuse

langfuse = Langfuse(
    secret_key="sk-lf-bfdf700d-821f-4391-ba4c-6c3db9fee987",
    public_key="pk-lf-b82284df-f7c6-4ea8-bad6-c150941debb2",
    host="http://langfuse-web.langfuse.svc.cluster.local:3000",
)
p = langfuse.create_trace_id()
langfuse.flush()
