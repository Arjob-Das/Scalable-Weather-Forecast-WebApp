# Changelog

## [0.2.1](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/compare/v0.2.0...v0.2.1) (2026-12-31)


### Bug Fixes

* **backend:** renormalize backend/mvnw.cmd line endings per .gitattributes ([#44](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/issues/44)) ([ec21988](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/ec219886deb9ee38079c9396cef60dd4b706c600))
* **ci:** harden PR guardrails, pin actions to SHAs, and test real weather HTTP client ([#46](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/issues/46)) ([c474a52](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/c474a52136bac734d9221a0c4007c6184d510e44))

## [0.2.0](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/compare/v0.1.0...v0.2.0) (2026-12-31)


### Features

* initial commit of scalable weather forecasting webapp with LSTM ML ([c61b93d](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/c61b93dffb56721b647bf5e0f9a6179b745daf9d))
* integrate ai-insights service, optimize ml cache serialization, and cleanup non-prod files ([ded1f35](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/ded1f35e34880e6daed6b54fc4a436faef756bce))


### Bug Fixes

* **ci:** type mocked Open-Meteo params for mypy and group Dependabot updates ([16e94b5](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/16e94b5b54413319b6df832b74019e30f888c9ed))
* **config:** harden K8s probes, CORS, Maven profiles, Dockerfiles, and deploy scripts ([839fd8f](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/839fd8fee46569cdc28bcbebdd70799e541002cf))
* **frontend:** declare field info before timeline useEffect in FieldDetail ([c6250c1](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/c6250c166d0027f2157fc2951200d7f802c155d1))
* remove BOM from deployment script ([24fa257](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/24fa25734887f251436cfe471f664e7438e7aea1))
* resolve scorecard bugs, harden K8s/Compose/secrets/Dockerfiles, remove node.exe, rewrite README ([913e71c](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/913e71c5da45e2777d81ddaf3c61b940f0cb9472))


### Documentation

* add table of contents and Maven command reference table to README ([7f3903d](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/7f3903d53cdbd99b9ab6d15654e8d4010ef25cc6))
* **github:** add structured issue forms, PR template, CODEOWNERS, and rulesets guide ([ed9da26](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/ed9da2681539e3cef5a038540cb43372677da067))


### CI/CD & Infrastructure

* add deterministic CI, PR guardrails, issue triage, Dependabot, and release chain ([7fb97fa](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/7fb97fab714186c4828bf01d745af2bc44b74e2c))
* **deps:** bump the github-actions group with 12 updates ([#29](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/issues/29)) ([2903dea](https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp/commit/2903deae5c86dcece6e5eee3249c3a525671daaa))
