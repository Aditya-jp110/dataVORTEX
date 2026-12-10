"""Local CSV upload interface for the dataVORTEX demo."""
import asyncio
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

st.set_page_config(page_title="dataVORTEX")
st.title("dataVORTEX")
st.caption("Run locally with your own Redis instance. Use sample or non-sensitive data.")
upload = st.file_uploader("Upload a CSV", type=["csv"])
use_sample = st.checkbox("Use the sample customer CSV", value=upload is None)
data = (Path(__file__).parent / "data/sample_customers.csv").read_bytes() if use_sample else (
    upload.getvalue() if upload is not None else None
)
if data is None:
    st.stop()
if len(data) > 10 * 1024 * 1024:
    st.error("Choose a CSV smaller than 10 MB for this demo.")
    st.stop()
try:
    preview = pd.read_csv(io.BytesIO(data), nrows=5)
except (ValueError, UnicodeError) as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()
if preview.empty:
    st.error("The CSV needs at least one data row.")
    st.stop()
st.dataframe(preview)
analysis_type = st.selectbox("Analysis", ["descriptive", "classification", "regression"])
target = None
if analysis_type != "descriptive":
    columns = list(preview.columns)
    target = st.selectbox("Target column", columns, index=columns.index("churn_risk") if use_sample else None)
if st.button("Run analysis", disabled=analysis_type != "descriptive" and target is None):
    st.session_state.pop("report", None)
    with st.spinner("Running the pipeline…"), TemporaryDirectory() as directory:
        path = Path(directory) / "input.csv"
        path.write_bytes(data)
        try:
            from agents.orchestrator_agent import OrchestratorAgent
            runner = OrchestratorAgent()
            response = runner.create_workflow({
                "type": "structured", "format": "csv", "source": "file",
                "file_path": str(path), "size_bytes": len(data), "is_streaming": False,
                "analysis_type": analysis_type, "target_column": target,
                "output_dir": directory,
            })
            if response.get("status") != "success":
                raise RuntimeError(response.get("message", "Could not start the workflow."))
            result = asyncio.run(runner.execute_workflow(response["output"]["workflow"]["workflow_id"]))
            if result.get("status") != "success":
                raise RuntimeError(result.get("message", "Analysis failed."))
            stages = result["output"]["results"]
            files = stages["visualization"]["output"]["visualizations"]
            import zipfile
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
                for item in files:
                    artifact = Path(item["path"])
                    output.write(artifact, arcname=artifact.name)
            st.session_state["report"] = archive.getvalue()
        except Exception as exc:
            st.error(f"Could not run the analysis: {exc}")
if "report" in st.session_state:
    st.download_button("Download report and charts", st.session_state["report"],
                       file_name="datavortex-report.zip", mime="application/zip")
