import { CostChip } from "../kit";
import { CHOOSE_METHOD, keptChoice } from "../lib/methodChoice";
import { CapabilityTool } from "./CapabilityTool";
import { MethodChoiceResult } from "./MethodChoiceResult";
import { PartSection } from "./PartSection";

/** How to answer many loads of the project's part: as fast as possible, within what the user allows. */
export function ChooseMethod() {
  return (
    <PartSection
      id="choose-method"
      title="Choose how to answer many loads"
      queryKey="method-choice"
      read={keptChoice}
      ask={(_, known) => <MethodChoiceResult doc={known} />}
      first="Compare the ways for your part"
      again="Choose again"
      prepare={(workspace) => (
        <CapabilityTool
          capability={CHOOSE_METHOD}
          title="Find the cheapest way that is accurate enough"
          intro={
            <p>
              Say how many other loads you expect to ask about and how far an answer may be from the solver. With
              enough loads for it to pay off, this solves loads on your part, picks interpolation or a reduced-order
              model from them, tests the pick on new loads and keeps it for quick answers below. With few loads it
              says to solve them, and spends no solve on finding that out. A dry run says how many solves it takes.{" "}
              <CostChip cost="SOLVER_ORACLE" />
            </p>
          }
          initial={workspace}
          runLabel="Choose the way"
          // The run shows its choice where every run of this capability does.
          view={() => null}
        />
      )}
    />
  );
}
