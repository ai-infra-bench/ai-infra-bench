import projects from "../generated/project-metadata.json" with { type: "json" };

export const projectMetadata = new Map(
  Object.values(projects).map((project) => [
    project.repository.toLowerCase(),
    project,
  ]),
);
