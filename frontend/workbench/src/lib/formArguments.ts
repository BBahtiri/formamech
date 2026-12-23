/** What a form asks for and sends, beyond what JSON Schema alone can say. */

export type Schema = Record<string, unknown>;

/** Schema key: `{other argument: [values]}` beside which this argument means something. `null` is the other one left out. */
export const ONLY_WITH = "x-only-with";

export const propertiesOf = (schema: Schema): Record<string, Schema> => (schema["properties"] ?? {}) as Record<string, Schema>;

/** Arguments that mean nothing beside the other values of the form, such as the radius of a block. */
export function idleArguments(schema: Schema, form: Record<string, unknown>): string[] {
  const properties = propertiesOf(schema);
  const isIdle = (name: string): boolean =>
    Object.entries((properties[name]?.[ONLY_WITH] ?? {}) as Record<string, unknown[]>).some(([other, values]) => {
      const byDefault = properties[other]?.["default"];
      return !values.includes((isIdle(other) ? byDefault : (form[other] ?? byDefault)) ?? null);
    });
  return Object.keys(properties).filter(isIdle);
}

/** The schema, or the values of a form, without some of the arguments. */
export const without = <T,>(all: Record<string, T>, names: string[]): Record<string, T> =>
  Object.fromEntries(Object.entries(all).filter(([name]) => !names.includes(name)));

/** Only some of the values of a form. */
export const only = <T,>(all: Record<string, T>, names: string[]): Record<string, T> =>
  Object.fromEntries(Object.entries(all).filter(([name]) => names.includes(name)));

/** How many values an optional list has when it is given, or null when that is open. */
const fixedLength = (schema: Schema, name: string): number | null => {
  const { minItems, maxItems } = propertiesOf(schema)[name] ?? {};
  const optional = !((schema["required"] ?? []) as string[]).includes(name);
  return optional && typeof minItems === "number" && minItems > 1 && minItems === maxItems ? minItems : null;
};

/**
 * The form after a change, where an optional point or direction is either whole or not there: its first
 * value brings the others along, and taking one away takes them all.
 */
export function wholeVectors(schema: Schema, before: Record<string, unknown>, after: Record<string, unknown>): Record<string, unknown> {
  const out = { ...after };
  for (const [name, value] of Object.entries(after)) {
    const length = fixedLength(schema, name);
    if (length === null || !Array.isArray(value) || value.length === length) continue;
    const had = before[name];
    if (value.length > (Array.isArray(had) ? had.length : 0)) out[name] = [...value, ...Array(length - value.length).fill(undefined)];
    else delete out[name];
  }
  return out;
}
