# Census salary classification with FastAPI

[GitHub](https://github.com/minghui97/census-fastapi) · [CI and deployment runs](https://github.com/minghui97/census-fastapi/actions/workflows/checks.yml)

 The [upstream starter](https://github.com/udacity/nd0821-c3-starter-code/tree/ea0b3d3265f00d31bbe2f88b3b57f50ce27f3c61) supplies the data and scaffold. Its license is retained.

## Live deployment · 17 December 2026

[Live API](https://census-fastapi-76b1.onrender.com/) · [Interactive docs](https://census-fastapi-76b1.onrender.com/docs) · [Actions run 50215938144](https://github.com/minghui97/census-fastapi/actions/runs/50215938144)

The protected main branch requires the checks job. The [CI run](screenshots/continuous_integration.png) tested commit 139f8bd, then its deploy job invoked the repository secret. [Render events](screenshots/continuous_deployment.png) show the same commit going live via the deploy hook. Render uses Python 3.13.18 on the free instance with provider auto-deploy off. Start with the [root GET](screenshots/live_get.png) to wake the service before running the two requests below. Cold starts can exceed 50 seconds.

```bash
python query.py https://census-fastapi-76b1.onrender.com --row 68
python query.py https://census-fastapi-76b1.onrender.com --row 398
```

The [captured query.py output](screenshots/live_post.png) and its [text transcript](screenshots/live.txt) show HTTP 200 for both requests. Row 68 was correctly classified as >50K. Row 398 was a false negative. A successful HTTP response only confirms that the request was served.

## Reproduce

Start in the extracted root on Linux with Python 3.13.18 and an activated environment outside this directory. Only load a trusted bundle. The project dependencies cover the exercised paths and omit unrelated classroom notebooks and fairness packages.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
flake8
echo tests/test_api.py | python sanitycheck.py
uvicorn main:app --host 127.0.0.1 --port 18219
```

In a second terminal, GET the root, then query the two evaluation rows. Stop the server with Ctrl+C.

```bash
curl http://127.0.0.1:18219/
python query.py http://127.0.0.1:18219 --row 68
python query.py http://127.0.0.1:18219 --row 398
```

Expect a greeting and two HTTP 200 responses, respectively >50K and <=50K. Both source labels are >50K. Row numbers exclude the header and start at zero. The second response is a model error. The Swagger example uses row zero and all fourteen public fields. Do not send salary. The service resolves its fitted bundle relative to main.py.

## Training and delivery

The supplied model works without training. To rebuild in a disposable copy, stop the server, run `python -m starter.train_model --evidence ../replay`, then restart it. This replaces model/census.joblib and slice_output.txt. The replay directory receives both data partitions by index and all holdout scores. The [card](model_card_template.md) explains the evaluation.

The [workflow](.github/workflows/checks.yml) checks pushes and pull requests. Only a successful push build on protected main may invoke the deploy job. Reproduction requires status checks on main, provider auto-deploy disabled to prevent an independent trigger, and a restricted RENDER_DEPLOY_HOOK_URL repository secret. The job uses the [Render commit parameter](https://render.com/docs/deploy-hooks) to select the tested SHA. Build from this root with `python -m pip install -r requirements.txt` and start with `uvicorn main:app --host 0.0.0.0 --port "$PORT"`. Verify the resulting release SHA, greeting and query.py against the hosted URL. A hook response alone cannot establish release success.
