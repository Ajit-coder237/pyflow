# Deploy the PyFlow demo on Render (free)

This repository includes a Streamlit showcase in demo/app.py.

## Deploy
1. Push this branch to GitHub and open a pull request into main.
2. Sign in to https://render.com and connect the GitHub account that owns Ajit-coder237/pyflow.
3. Choose New → Blueprint and select the repository/branch containing render.yaml.
4. Review the service named pyflow-live-demo; select the Free instance.
5. Apply the blueprint and wait for the first deployment to finish.
6. Open the generated Render service URL (the exact hostname is assigned by Render).

## Important free-tier behavior
- Free web services spin down after 15 minutes without traffic and can take around a minute to wake.
- The free instance is suitable for a research/demo preview, not production.
- The local filesystem is ephemeral; this demo generates temporary synthetic CSV data and does not promise persistent uploads.
- Keep the live demo workload moderate (10k–25k rows is a good presentation default). The website's live timings are observations on the hosting instance, not the benchmark results in docs/RESULTS.md.

## Local run
python -m pip install -e .
python -m pip install -r demo/requirements.txt
streamlit run demo/app.py

## Architecture
The app imports the PyFlow package directly from this repository. It does not need a second nested clone.
