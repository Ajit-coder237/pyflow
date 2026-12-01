# Deploy the PyFlow demo

The showcase is a Streamlit app at demo/app.py. The easiest free host for this app is Streamlit Community Cloud. A Render Blueprint is also included as an alternative.

## Recommended: Streamlit Community Cloud (free)

1. Open https://share.streamlit.io and sign in with GitHub.
2. Authorize Streamlit Community Cloud to access the Ajit-coder237/pyflow repository.
3. Click Create app.
4. Select repository: Ajit-coder237/pyflow.
5. Select branch: chore/host-streamlit-demo.
6. Set the app file path to: demo/app.py.
7. In Advanced settings, choose Python 3.12 (the repository supports Python 3.10+).
8. Deploy. Streamlit will install the requirements file located beside the app entrypoint.
9. Choose a memorable app subdomain such as pyflow-engine-demo if it is available.

The app will receive a public streamlit.app URL once deployment succeeds.

## Alternative: Render (free)

A Render Blueprint is configured in render.yaml.

1. Sign in to https://render.com and connect the GitHub account that owns Ajit-coder237/pyflow.
2. Choose New → Blueprint and select the repository.
3. Select branch chore/host-streamlit-demo if prompted.
4. Review the service named pyflow-live-demo and choose the Free instance.
5. Apply the blueprint and wait for deployment.
6. Open the generated Render service URL.

Render free web services spin down after 15 minutes without traffic and may take around a minute to wake. For a presentation, open the site and run the demo shortly before the session.

## Important demo limitations

- This is a research/demo preview, not a production service.
- The demo generates a temporary synthetic CSV; it does not store persistent uploads.
- Keep the live workload moderate (10k–25k rows is a good presentation default).
- Live timings are observations on the hosting machine, not the published benchmark results in docs/RESULTS.md.
- The benchmark results must continue to be presented with their original hardware and workload caveats.

## Local run

From the repository root:

    python -m pip install -e .
    python -m pip install -r demo/requirements.txt
    streamlit run demo/app.py

The app imports the PyFlow package directly from this repository; it does not need a second nested clone.
