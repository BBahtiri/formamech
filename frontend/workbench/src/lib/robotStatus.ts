/** `robots/my_arm.robot.json` → `my_arm`. */
export const robotNameOf = (file: string): string => file.replace(/^.*\//, "").replace(/\.robot\.json$/, "");

/** Where a robotics capability has its step on the Robotics page. */
export const stepAnchor = (capability: string): string => `vt-${capability}`;

/** The tab under Controllers that step is on: a contact log can be checked without a robot. */
export const stepTab = (capability: string): string =>
  capability === "robotics.contact_log_check" || capability === "robotics.import_wrench_trace" ? "import" : "robot";
