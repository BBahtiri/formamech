import type {
  ClientVerificationReport,
  LoadedFmbBundle,
} from "../core/types";

export interface PassportDrawerProps {
  bundle: LoadedFmbBundle;
  verification: ClientVerificationReport | null;
  tampered: boolean;
  onSimulateTamper: () => void;
  onRestoreBundle: () => void;
}

export function PassportDrawer({
  bundle,
  verification,
  tampered,
  onSimulateTamper,
  onRestoreBundle,
}: PassportDrawerProps) {
  const passport = bundle.passport;
  const ep = passport?.epistemic_posture;
  const cou = passport?.context_of_use;
  const cre = passport?.deterministic_cre;
  const conf = passport?.conformal;

  return (
    <aside className="fm-passport-sheet" aria-label="Credibility passport">
      <section className="fm-section">
        <div className="fm-passport-head">
          <h2>Credibility passport</h2>
          <span
            className={`fm-passport-state ${
              verification?.verified ? "ok" : "bad"
            }`}
            data-testid="passport-status-badge"
          >
            {verification
              ? verification.verified
                ? "Verified"
                : "Tampered"
              : "Checking"}
          </span>
        </div>

        <p className="fm-passport-copy">
          Verified locally with Web Crypto SHA-256 over canonical RFC 8785
          digests. No bundle bytes leave this browser.
        </p>

        {!tampered ? (
          <button
            type="button"
            className="fm-btn-secondary fm-btn-danger-outline"
            onClick={onSimulateTamper}
          >
            Simulate 1-byte tamper
          </button>
        ) : (
          <button
            type="button"
            className="fm-btn-primary"
            onClick={onRestoreBundle}
          >
            Restore verified bundle
          </button>
        )}

        {verification && verification.errors.length > 0 && (
          <div className="fm-alert-danger" role="alert">
            <strong>Integrity failure detected</strong>
            <ul>
              {verification.errors.map((err) => (
                <li key={err}>{err}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {ep && (
        <section className="fm-section">
          <h2>Epistemic posture</h2>
          <dl className="fm-kv-list">
            <div className="fm-kv-row">
              <dt>Numerical verification</dt>
              <dd>{ep.numerical_claim_level}</dd>
            </div>
            <div className="fm-kv-row">
              <dt>Per-inference tier</dt>
              <dd>{ep.verification_tier}</dd>
            </div>
            <div className="fm-kv-row">
              <dt>Physical validation</dt>
              <dd
                className={
                  ep.experimental_validation_tier === "UNVALIDATED"
                    ? "caution"
                    : "verified"
                }
              >
                {ep.experimental_validation_tier}
              </dd>
            </div>
            <div className="fm-kv-row">
              <dt>ASME V&amp;V 40 risk</dt>
              <dd>{cou?.risk_tier ?? "MEDIUM"}</dd>
            </div>
          </dl>
        </section>
      )}

      {cou && (
        <section className="fm-section">
          <h2>Context of use</h2>
          <p className="fm-prose">
            <strong>Question:</strong> {cou.question_of_interest}
          </p>
          <p className="fm-prose">
            <strong>Envelope:</strong> {cou.operational_envelope}
          </p>
        </section>
      )}

      {(conf || cre) && (
        <section className="fm-section">
          <h2>Mathematical guarantees</h2>
          <dl className="fm-kv-list">
            {conf && (
              <>
                <div className="fm-kv-row">
                  <dt>Conformal method</dt>
                  <dd>{conf.method}</dd>
                </div>
                <div className="fm-kv-row">
                  <dt>Target vs empirical</dt>
                  <dd>
                    {((1 - conf.alpha) * 100).toFixed(0)}% /{" "}
                    {(conf.empirical_coverage * 100).toFixed(1)}%
                  </dd>
                </div>
                <div className="fm-kv-row">
                  <dt>Mean tube width</dt>
                  <dd>
                    {conf.mean_interval_width.toFixed(2)} {conf.unit}
                  </dd>
                </div>
              </>
            )}
            {cre && (
              <>
                <div className="fm-kv-row">
                  <dt>CRE regime</dt>
                  <dd>{cre.bound_regime}</dd>
                </div>
                <div className="fm-kv-row">
                  <dt>Energy enclosure</dt>
                  <dd>
                    [{cre.qoi_lower.toFixed(2)}, {cre.qoi_upper.toFixed(2)}]{" "}
                    {cre.unit}
                  </dd>
                </div>
              </>
            )}
          </dl>
        </section>
      )}

      <section className="fm-section">
        <h2>Verified archive digests</h2>
        <table className="fm-digest-table">
          <tbody>
            <tr>
              <td>fmb.manifest.json</td>
              <td
                className={
                  verification?.manifestDigestOk
                    ? "fm-digest-ok"
                    : "fm-digest-bad"
                }
              >
                {(verification?.computedManifestSha256 ?? "").slice(0, 12)}...
              </td>
            </tr>
            {(verification?.fileAudits ?? []).map((f) => (
              <tr key={f.relpath}>
                <td>{f.relpath}</td>
                <td className={f.ok ? "fm-digest-ok" : "fm-digest-bad"}>
                  {f.ok ? "Match" : "Mismatch"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {passport?.limitations && passport.limitations.length > 0 && (
        <section className="fm-section">
          <h2>Declared limitations</h2>
          <ul className="fm-limits-list">
            {passport.limitations.map((lim) => (
              <li key={lim}>{lim}</li>
            ))}
          </ul>
        </section>
      )}
    </aside>
  );
}
