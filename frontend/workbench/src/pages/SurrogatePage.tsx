import { ReuseGate } from "../components/ReuseGate";
import { PageView } from "./PageView";

/** Surrogate hub: the reuse gate first, then every other surrogate capability. */
export function SurrogatePage() {
  return <PageView pageId="surrogate" lead={<ReuseGate />} />;
}
