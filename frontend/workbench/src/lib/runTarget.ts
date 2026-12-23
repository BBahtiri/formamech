import type { Project } from "../api/types";
import { workspaceOfPreview } from "./faceRoles";
import { ONLY_WITH, propertiesOf, type Schema } from "./formArguments";

/** Some analyses run on a part of the project or on a built-in test piece. This is the second. */
export const TEST_PIECE = "";

/** Added to a link to the Analysis page: open the analysis on its test piece, whatever parts there are. */
export const ON_TEST_PIECE = "&on=test-piece";

const listed = (schema: Schema, key: string): string[] => {
  const names = schema[key];
  return Array.isArray(names) ? names.filter((n): n is string => typeof n === "string") : [];
};

/** Whether the analysis can run on either. */
export const runsOnEither = (schema: Schema): boolean => listed(schema, "x-part-arguments").includes("workspace_dir");

/** The choice of another part. Without one, the form says where to add it. */
const amongParts = (def: Schema, folders: string[]): Schema => {
  if (folders.length > 0) return { ...def, enum: folders };
  const { [ONLY_WITH]: only, title } = def;
  return {
    type: "null",
    title,
    description: "This project has no other part yet. Add it on the Geometry page as a part of its own.",
    ...(only === undefined ? {} : { [ONLY_WITH]: only }),
  };
};

/**
 * The schema with only the arguments that apply where it runs, so the form asks for nothing else. An
 * argument that names another part of the project offers the `parts` there are.
 */
export function schemaFor(schema: Schema, target: string, parts: string[] = []): Schema {
  if (!runsOnEither(schema)) return schema;
  const others = new Set(listed(schema, target === TEST_PIECE ? "x-part-arguments" : "x-test-piece-arguments"));
  const folders = parts.filter((folder) => folder !== target);
  return {
    ...schema,
    properties: Object.fromEntries(
      Object.entries(propertiesOf(schema))
        .filter(([name]) => !others.has(name))
        .map(([name, def]) => [name, def["x-part-folder"] === true ? amongParts(def, folders) : def]),
    ),
  };
}

/** A folder for a new part, named after its file or template, that no other part has. */
export function newPartFolder(name: string, taken: string[]): string {
  const base =
    name
      .replace(/\.[^.]*$/, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 40) || "part";
  let folder = base;
  for (let k = 2; taken.includes(folder); k += 1) folder = `${base}_${k}`;
  return folder;
}

/** Folders of the meshed parts of the project, the one worked on last first. */
export function partFolders(project: Project | undefined): string[] {
  const previews = [...(project?.previews ?? [])].sort((a, b) => b.mtime - a.mtime);
  return [...new Set(previews.map((p) => workspaceOfPreview(p.path)))];
}
