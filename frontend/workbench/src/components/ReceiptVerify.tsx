import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { ReceiptVerification } from "../api/types";
import { Button, StatusBadge } from "../kit";

/** Download a receipt as a JSON file so it can be shared and checked elsewhere. */
export function downloadJson(name: string, data: unknown): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

/**
 * Independently re-checks a trust receipt: its SHA-256 and that the claim level
 * stays inside what the evidence allows. A receipt that was edited fails here.
 */
export function ReceiptVerify({ receipt, fileName }: { receipt: Record<string, unknown>; fileName: string }) {
  const qc = useQueryClient();
  const [result, setResult] = useState<ReceiptVerification | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const verify = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("governance.verify_receipt", { receipt }, false);
      if (!env.ok || !env.result) {
        setError(env.error_message ?? "Verification could not run.");
      } else {
        setResult(env.result as unknown as ReceiptVerification);
      }
      void qc.invalidateQueries({ queryKey: ["ledger"] });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row">
        <Button variant="tertiary" disabled={busy} onClick={() => void verify()}>
          Verify receipt
        </Button>
        <Button variant="tertiary" onClick={() => downloadJson(fileName, receipt)}>
          Download receipt
        </Button>
        {result ? (
          <StatusBadge tone={result.verified ? "ok" : "refused"}>
            {result.verified ? "receipt verified" : "receipt does not match"}
          </StatusBadge>
        ) : null}
      </div>
      {result && !result.verified ? (
        <ul className="muted" style={{ margin: 0 }}>
          {result.errors.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
      ) : null}
      {error ? (
        <div className="banner" role="alert">
          {error}
        </div>
      ) : null}
    </div>
  );
}
