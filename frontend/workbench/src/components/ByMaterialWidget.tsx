import type { WidgetProps } from "@rjsf/utils";

const CHOICES = [
  { label: "By the material", value: undefined },
  { label: "Yes", value: true },
  { label: "No", value: false },
];

/** A switch that is on or off by the material when nobody sets it. An empty box would say that it is off. */
export function ByMaterialWidget({ id, value, onChange, disabled, readonly }: WidgetProps) {
  const chosen = CHOICES.findIndex((choice) => choice.value === value);
  return (
    <select id={id} value={Math.max(chosen, 0)} disabled={disabled || readonly} onChange={(e) => onChange(CHOICES[Number(e.target.value)]?.value)}>
      {CHOICES.map((choice, i) => (
        <option key={choice.label} value={i}>
          {choice.label}
        </option>
      ))}
    </select>
  );
}
