import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CostChip, EmptyState, ReceiptChip, StatusBadge } from "../kit";

describe("kit", () => {
  it("shows the cost of a capability in plain words", () => {
    render(<CostChip cost="TRAINING_JOB" />);
    expect(screen.getByText("training job")).toBeInTheDocument();
  });

  it("renders trust badges with their tone class", () => {
    render(<StatusBadge tone="refused">Refused</StatusBadge>);
    expect(screen.getByText("Refused")).toHaveClass("badge-refused");
  });

  it("truncates receipts but keeps the full hash in the title", () => {
    render(<ReceiptChip sha={"a".repeat(64)} />);
    const chip = screen.getByText(/receipt aaaaaaaaaaaa/);
    expect(chip).toHaveAttribute("title", "a".repeat(64));
  });

  it("an empty state offers exactly the action it is given", () => {
    render(<EmptyState title="Nothing" action={<button>Do it</button>} />);
    expect(screen.getAllByRole("button")).toHaveLength(1);
  });
});
