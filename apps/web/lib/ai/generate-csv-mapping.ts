"use server";

import { anthropic } from "@ai-sdk/anthropic";
import { createStreamableValue } from "@ai-sdk/rsc";
import { Output, streamText } from "ai";
import * as z from "zod/v4";

const SAGE_CONTROLLER_SLUG = "map-csv-import-columns-link";
const DEFAULT_LEVANTO_API_BASE_URL = "https://api.levanto.ai";
const DEFAULT_NO_MATCHING_COLUMN = "No matching column";
const SAGE_TIMEOUT_MS = 15_000;
// Cell values are only used as hints for mapping columns, so keep them short.
const MAX_CELL_LENGTH = 100;
const MAX_SAMPLE_ROWS = 3;

const SAGE_FIELDS = [
  {
    field: "link",
    instructions:
      "Which CSV column holds the short link itself, including the domain and path? You are mapping columns, not values.",
  },
  {
    field: "url",
    instructions:
      "Which CSV column holds the full destination URL of the short link? You are mapping columns, not values.",
  },
  {
    field: "title",
    instructions:
      "Which CSV column holds the title of the short link? You are mapping columns, not values.",
  },
  {
    field: "description",
    instructions:
      "Which CSV column holds the description of the short link? Do not pick a column that holds tags. You are mapping columns, not values.",
  },
  {
    field: "tags",
    instructions:
      "Which CSV column holds a comma-separated list of tags for organizing the short link? This is NOT the description. You are mapping columns, not values.",
  },
  {
    field: "createdAt",
    instructions:
      "Which CSV column holds the date and time the short link was created? You are mapping columns, not values.",
  },
] as const;

type MappingField = (typeof SAGE_FIELDS)[number]["field"];

type CsvMappingStream = ReturnType<typeof createStreamableValue>;

// Sage is strictly opt-in via CSV_MAPPING_PROVIDER=sage. Any other value (or
// unset) keeps the existing Anthropic behavior, so deploys never switch
// providers implicitly.
function getCsvMappingProvider(): "sage" | "anthropic" {
  const provider = process.env.CSV_MAPPING_PROVIDER?.trim().toLowerCase();
  if (provider !== "sage") return "anthropic";

  if (!process.env.LEVANTO_API_KEY) {
    console.warn(
      "CSV_MAPPING_PROVIDER=sage but LEVANTO_API_KEY is not set. Falling back to Anthropic.",
    );
    return "anthropic";
  }

  return "sage";
}

function normalizeColumns(fieldColumns: string[]) {
  return Array.from(
    new Set(fieldColumns.filter((column) => column && column.trim() !== "")),
  );
}

// Pick a "none of the above" option label that can't collide with a real header.
function getNoMatchOption(columns: string[]) {
  let option = DEFAULT_NO_MATCHING_COLUMN;
  while (columns.includes(option)) option = `${option} (none)`;
  return option;
}

function truncateCell(value: unknown) {
  const str = typeof value === "string" ? value : String(value ?? "");
  return str.length > MAX_CELL_LENGTH
    ? `${str.slice(0, MAX_CELL_LENGTH)}…`
    : str;
}

function buildSampleContent(
  columns: string[],
  firstRows: Record<string, string>[],
) {
  const rows = firstRows
    .slice(0, MAX_SAMPLE_ROWS)
    .map((row) =>
      JSON.stringify(
        Object.fromEntries(
          Object.entries(row).map(([key, value]) => [key, truncateCell(value)]),
        ),
      ),
    );

  return (
    `Columns:\n${columns.join(",")}\n\n` +
    `First few rows of data:\n` +
    rows.join("\n")
  );
}

async function decideColumn({
  field,
  instructions,
  content,
  columns,
  noMatchOption,
}: {
  field: MappingField;
  instructions: string;
  content: string;
  columns: string[];
  noMatchOption: string;
}): Promise<string | null> {
  const baseUrl = (
    process.env.LEVANTO_API_BASE_URL || DEFAULT_LEVANTO_API_BASE_URL
  ).replace(/\/+$/, "");

  const res = await fetch(`${baseUrl}/decide`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.LEVANTO_API_KEY}`,
      "X-Levanto-Controller": SAGE_CONTROLLER_SLUG,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      content,
      question: {
        id: `csv_column_for_${field.toLowerCase()}`,
        kind: "choice",
        instructions,
        options: [
          ...columns.map((column) => ({
            option: column,
            description: `CSV column "${column}"`,
          })),
          {
            option: noMatchOption,
            description: "None of the CSV columns match this field",
          },
        ],
      },
    }),
    signal: AbortSignal.timeout(SAGE_TIMEOUT_MS),
  });

  if (!res.ok) {
    throw new Error(`Levanto Sage request failed with status ${res.status}`);
  }

  const data = (await res.json()) as { result?: { chosen?: string | null } };
  const chosen = data?.result?.chosen;

  if (
    typeof chosen !== "string" ||
    chosen === noMatchOption ||
    !columns.includes(chosen)
  ) {
    return null;
  }

  return chosen;
}

// Returns true if at least one Sage request succeeded.
async function mapWithSage(
  stream: CsvMappingStream,
  fieldColumns: string[],
  firstRows: Record<string, string>[],
) {
  const columns = normalizeColumns(fieldColumns);
  const noMatchOption = getNoMatchOption(columns);
  const content = buildSampleContent(columns, firstRows);

  const resolved: Partial<Record<MappingField, string>> = {};
  let succeeded = 0;

  await Promise.all(
    SAGE_FIELDS.map(async ({ field, instructions }) => {
      try {
        const column = await decideColumn({
          field,
          instructions,
          content,
          columns,
          noMatchOption,
        });
        succeeded++;
        if (column) {
          resolved[field] = column;
          stream.update({ ...resolved });
        }
      } catch (error) {
        console.error(`Failed to map CSV column for "${field}"`, error);
      }
    }),
  );

  return succeeded > 0;
}

async function mapWithAnthropic(
  stream: CsvMappingStream,
  fieldColumns: string[],
  firstRows: Record<string, string>[],
) {
  const { partialOutputStream } = streamText({
    model: anthropic("claude-sonnet-4-6"),
    output: Output.object({
      schema: z.object({
        link: z
          .string()
          .optional()
          .describe("The shortlink (link), including the domain and path."),
        url: z.string().optional().describe("The full URL of the shortlink"),
        title: z.string().optional().describe("The title of the shortlink"),
        description: z
          .string()
          .optional()
          .describe("The description of the shortlink"),
        tags: z
          .string()
          .optional()
          .describe(
            "A comma-separated list of tags for shortlink organization (NOT to be mapped to a description).",
          ),
        createdAt: z
          .string()
          .optional()
          .describe("The date and time the shortlink was created (createdAt)"),
      }),
    }),
    prompt:
      `The following columns are the headings from a CSV import file for importing a company's short links. ` +
      `Map these column names to the correct fields in our database (link, url, title, description, tags, createdAt) by providing the matching column name for each field.` +
      `You may also consult the first few rows of data to help you make the mapping, but you are mapping the columns, not the values. ` +
      `If you are not sure or there is no matching column, omit the value.\n\n` +
      `Columns:\n${fieldColumns.join(",")}\n\n` +
      `First few rows of data:\n` +
      firstRows.map((row) => JSON.stringify(row)).join("\n"),
    temperature: 0.2,
  });

  for await (const partialObject of partialOutputStream) {
    stream.update(partialObject);
  }
}

export async function generateCsvMapping(
  fieldColumns: string[],
  firstRows: Record<string, string>[],
) {
  const stream = createStreamableValue();

  (async () => {
    try {
      if (getCsvMappingProvider() === "sage") {
        const ok = await mapWithSage(stream, fieldColumns, firstRows);
        if (ok) {
          stream.done();
          return;
        }
        // Every Sage request failed (bad key, outage, timeouts): fall back.
        console.error(
          "All Levanto Sage CSV mapping requests failed. Falling back to Anthropic.",
        );
      }

      await mapWithAnthropic(stream, fieldColumns, firstRows);
      stream.done();
    } catch (error) {
      console.error("Failed to generate CSV mapping", error);
      // Surface the failure so the client can tell it apart from "no matches".
      stream.error(error instanceof Error ? error.message : "Mapping failed");
    }
  })();

  return { object: stream.value };
}
