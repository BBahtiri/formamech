import { Button, Card, CostChip, EmptyState, EpistemicBanner, Kbd, ReceiptChip, Spinner, Stat, StatusBadge, WindowBar } from "../kit";

/** Visual reference for every kit component, used for screenshot baselines. */
export function KitGallery() {
  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Design system</span>
        <h1>UI kit</h1>
        <p className="muted">Linear theme. One primary action per view; colour carries meaning only on trust badges.</p>
      </div>
      <Card>
        <div className="stack">
          <h2 className="h-card">Buttons</h2>
          <div className="row">
            <Button variant="primary">Primary</Button>
            <Button>Secondary</Button>
            <Button variant="tertiary">Tertiary</Button>
            <Button variant="primary" disabled>
              Disabled
            </Button>
          </div>
        </div>
      </Card>
      <Card>
        <div className="stack">
          <h2 className="h-card">Trust badges</h2>
          <div className="row">
            <StatusBadge tone="certified">Certified</StatusBadge>
            <StatusBadge tone="heldout">Held out</StatusBadge>
            <StatusBadge tone="fallback">Fell back to FEM</StatusBadge>
            <StatusBadge tone="refused">Refused</StatusBadge>
            <StatusBadge tone="unverified">Not verified</StatusBadge>
            <StatusBadge tone="running">Running</StatusBadge>
          </div>
        </div>
      </Card>
      <Card>
        <div className="stack">
          <h2 className="h-card">Window bars</h2>
          <WindowBar label="Stiffness" domain={[160, 240]} min={180} max={220} points={[201]} display="201 N/mm" />
          <WindowBar label="Stiffness, certified" domain={[160, 240]} min={180} max={220} interval={[171, 196]} display="171 to 196 N/mm" />
          <WindowBar label="Largest displacement" domain={[0, 0.6]} min={null} max={0.5} points={[0.31, 0.34, 0.36]} display="0.31 to 0.36 mm" />
        </div>
      </Card>
      <Card>
        <div className="stack">
          <h2 className="h-card">Cost chips, receipt, shortcut</h2>
          <div className="row">
            <CostChip cost="ZERO_SOLVE" />
            <CostChip cost="SURROGATE" />
            <CostChip cost="SOLVER_ORACLE" />
            <CostChip cost="TRAINING_JOB" />
            <ReceiptChip sha="3f2a9c1b7d4e5f60aabbccdd" />
            <Kbd>Ctrl</Kbd>
            <Kbd>K</Kbd>
            <Spinner />
          </div>
        </div>
      </Card>
      <div className="grid grid-3">
        <Card>
          <Stat label="speed-up vs FEM" value="3,348×" hint="mono numbers" />
        </Card>
        <Card featured>
          <Stat label="featured card" value="0.000 mm" />
        </Card>
        <Card>
          <Stat label="residual" value="1.2e-12" />
        </Card>
      </div>
      <EmptyState title="Empty state" detail="One sentence and exactly one next action." action={<Button variant="primary">Next action</Button>} />
      <EpistemicBanner>Numerical verification against the declared discrete FEM model only.</EpistemicBanner>
    </>
  );
}
