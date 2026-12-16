# Security and intended use

Use the service with synthetic features for local evaluation and demos. An industrial deployment
would require separate validation, authenticated access, transport security, resource limits,
and an approved human-review process. The model returns event probabilities for a vehicle-day.

The API rejects unexpected fields, non-finite inputs, and invalid units. It returns validation
errors without reflecting field values. Keep the service bound to loopback for the local demo.

Create serving bundles with `model_bundle.py` in a trusted environment. The manifest checks
feature order and verifies the native XGBoost bytes against a SHA-256 checksum. A checksum detects
accidental changes. Provenance and access controls establish artifact trust. Load joblib files
from the earlier baseline only if you created or otherwise trust them.

Use a private channel for security reports. Include the affected commit, environment, expected
behavior, and a synthetic reproduction that leaves employer and personnel records private.
