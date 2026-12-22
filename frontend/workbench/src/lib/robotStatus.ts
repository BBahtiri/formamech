/** `robots/my_arm.robot.json` → `my_arm`. */
export const robotNameOf = (file: string): string => file.replace(/^.*\//, "").replace(/\.robot\.json$/, "");

/** Where a robotics capability has its step on the Robotics page. */
export const stepAnchor = (capability: string): string => `vt-${capability}`;
