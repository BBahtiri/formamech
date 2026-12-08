import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { CostChip, EmptyState, ReceiptChip, StatusBadge, Tabs } from "../kit";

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

describe("Tabs", () => {
  const tabs = [
    { id: "a", label: "First" },
    { id: "b", label: "Second" },
    { id: "c", label: "Third" },
  ] as const;

  function Harness() {
    const [value, setValue] = useState<"a" | "b" | "c">("a");
    return (
      <Tabs label="Demo" tabs={tabs} value={value} onChange={setValue}>
        <p>panel {value}</p>
      </Tabs>
    );
  }

  it("has one tab stop and labels the panel by the selected tab", () => {
    render(<Harness />);
    expect(screen.getByRole("tab", { name: "First" })).toHaveAttribute("tabindex", "0");
    expect(screen.getByRole("tab", { name: "Second" })).toHaveAttribute("tabindex", "-1");
    expect(screen.getByRole("tabpanel")).toHaveAccessibleName("First");
  });

  it("moves with the arrow keys, wraps around, and supports Home and End", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    screen.getByRole("tab", { name: "First" }).focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Second" })).toHaveFocus();
    expect(screen.getByText("panel b")).toBeInTheDocument();
    await user.keyboard("{End}");
    expect(screen.getByRole("tab", { name: "Third" })).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "First" })).toHaveFocus();
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "Third" })).toHaveFocus();
    await user.keyboard("{Home}");
    expect(screen.getByRole("tab", { name: "First" })).toHaveFocus();
  });
});
