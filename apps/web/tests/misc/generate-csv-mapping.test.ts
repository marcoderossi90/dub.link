import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => {
  const state: {
    current: any;
    error: any;
    finished: Promise<void>;
  } = { current: undefined, error: undefined, finished: Promise.resolve() };
  return { state, streamText: vi.fn() };
});

vi.mock("@ai-sdk/anthropic", () => ({ anthropic: vi.fn(() => "model") }));
vi.mock("ai", () => ({
  Output: { object: vi.fn() },
  streamText: mocks.streamText,
}));
vi.mock("@ai-sdk/rsc", () => ({
  createStreamableValue: () => {
    const state = mocks.state;
    state.current = undefined;
    state.error = undefined;
    let resolve!: () => void;
    state.finished = new Promise<void>((r) => (resolve = r));
    return {
      value: {},
      update: (v: any) => {
        state.current = v;
      },
      done: () => resolve(),
      error: (e: any) => {
        state.error = e;
        resolve();
      },
    };
  },
}));

import { generateCsvMapping } from "@/lib/ai/generate-csv-mapping";

const HEADERS = [
  "Short link",
  "Destination URL",
  "Title",
  "Notes",
  "Labels",
  "Created",
];

const EXPECTED: Record<string, string> = {
  link: "Short link",
  url: "Destination URL",
  title: "Title",
  description: "Notes",
  tags: "Labels",
  createdAt: "Created",
};

const ROWS = [
  { "Short link": "dub.sh/a", "Destination URL": "https://a.com" },
  { "Short link": "dub.sh/b", "Destination URL": "https://b.com" },
  { "Short link": "dub.sh/c", "Destination URL": "https://c.com" },
] as Record<string, string>[];

function mockSage(
  answers: Record<string, string | null | ((options: string[]) => string)>,
) {
  return vi.fn(async (_url: string, init: any) => {
    const body = JSON.parse(init.body);
    const id: string = body.question.id;
    const options: string[] = body.question.options.map((o: any) => o.option);
    const field = Object.keys(answers).find(
      (f) => id === `csv_column_for_${f.toLowerCase()}`,
    );
    const answer = field ? answers[field] : null;
    return {
      ok: true,
      status: 200,
      json: async () => ({
        result: {
          chosen: typeof answer === "function" ? answer(options) : answer,
          confidence: 0.9,
        },
      }),
    } as Response;
  });
}

async function run(headers: string[], rows: Record<string, string>[]) {
  await generateCsvMapping(headers, rows);
  await mocks.state.finished;
  return mocks.state.current;
}

function mockAnthropicStream(partials: Record<string, string>[]) {
  mocks.streamText.mockReturnValue({
    partialOutputStream: (async function* () {
      for (const p of partials) yield p;
    })(),
  });
}

describe("generateCsvMapping", () => {
  beforeEach(() => {
    vi.stubEnv("LEVANTO_API_BASE_URL", "https://api.levanto.test");
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "warn").mockImplementation(() => {});
    mocks.streamText.mockReset();
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  describe("provider selection", () => {
    it("defaults to Anthropic even when LEVANTO_API_KEY is set", async () => {
      vi.stubEnv("LEVANTO_API_KEY", "test-key");
      vi.stubEnv("CSV_MAPPING_PROVIDER", "");
      const fetchMock = vi.fn();
      vi.stubGlobal("fetch", fetchMock);
      mockAnthropicStream([{ link: "Short link" }]);

      const result = await run(HEADERS, ROWS);

      expect(result).toEqual({ link: "Short link" });
      expect(fetchMock).not.toHaveBeenCalled();
      expect(mocks.streamText).toHaveBeenCalledTimes(1);
    });

    it("uses Anthropic when CSV_MAPPING_PROVIDER=anthropic (rollback)", async () => {
      vi.stubEnv("LEVANTO_API_KEY", "test-key");
      vi.stubEnv("CSV_MAPPING_PROVIDER", "anthropic");
      const fetchMock = vi.fn();
      vi.stubGlobal("fetch", fetchMock);
      mockAnthropicStream([{ link: "Short link" }, EXPECTED]);

      const result = await run(HEADERS, ROWS);

      expect(result).toEqual(EXPECTED);
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("falls back to Anthropic when sage is selected without an API key", async () => {
      vi.stubEnv("CSV_MAPPING_PROVIDER", "sage");
      vi.stubEnv("LEVANTO_API_KEY", "");
      const fetchMock = vi.fn();
      vi.stubGlobal("fetch", fetchMock);
      mockAnthropicStream([{ title: "Title" }]);

      const result = await run(HEADERS, ROWS);

      expect(result).toEqual({ title: "Title" });
      expect(fetchMock).not.toHaveBeenCalled();
    });
  });

  describe("sage", () => {
    beforeEach(() => {
      vi.stubEnv("CSV_MAPPING_PROVIDER", "sage");
      vi.stubEnv("LEVANTO_API_KEY", "test-key");
    });

    it("maps each field and sends the controller header", async () => {
      const fetchMock = mockSage(EXPECTED);
      vi.stubGlobal("fetch", fetchMock);

      const result = await run(HEADERS, ROWS);

      expect(result).toEqual(EXPECTED);
      expect(fetchMock).toHaveBeenCalledTimes(6);
      expect(mocks.streamText).not.toHaveBeenCalled();

      const [url, init] = fetchMock.mock.calls[0] as [string, any];
      expect(url).toBe("https://api.levanto.test/decide");
      expect(init.headers["X-Levanto-Controller"]).toBe(
        "map-csv-import-columns-link",
      );
      expect(init.headers.Authorization).toBe("Bearer test-key");
    });

    it("omits fields when Sage returns null or no matching column", async () => {
      vi.stubGlobal(
        "fetch",
        mockSage({ ...EXPECTED, createdAt: null, tags: "No matching column" }),
      );

      const result = await run(
        ["Short link", "Destination URL", "Title", "Notes"],
        ROWS,
      );

      expect(result).not.toHaveProperty("createdAt");
      expect(result).not.toHaveProperty("tags");
      expect(result.link).toBe("Short link");
    });

    it("ignores answers that are not one of the file columns", async () => {
      vi.stubGlobal("fetch", mockSage({ ...EXPECTED, title: "Bogus" }));

      const result = await run(HEADERS, ROWS);

      expect(result).not.toHaveProperty("title");
    });

    it("dedupes and filters headers and avoids colliding with a real 'No matching column' header", async () => {
      const fetchMock = mockSage({
        title: "No matching column",
        // Pick the real header whose name equals the default sentinel.
        description: (options) =>
          options.find((o) => o === "No matching column")!,
      });
      vi.stubGlobal("fetch", fetchMock);

      const result = await run(
        ["Title", "Title", "", "  ", "No matching column"],
        ROWS,
      );

      const body = JSON.parse((fetchMock.mock.calls[0][1] as any).body);
      const options: string[] = body.question.options.map((o: any) => o.option);
      expect(new Set(options).size).toBe(options.length);
      expect(options).toContain("Title");
      expect(options).toContain("No matching column");
      expect(options).toContain("No matching column (none)");
      expect(options).not.toContain("");
      expect(options.filter((o) => o === "Title")).toHaveLength(1);

      // The real header is a valid answer, not treated as "no match".
      expect(result.description).toBe("No matching column");
    });

    it("truncates the sample payload", async () => {
      const fetchMock = mockSage(EXPECTED);
      vi.stubGlobal("fetch", fetchMock);

      await run(HEADERS, [
        { Title: "x".repeat(5000) },
        { Title: "b" },
        { Title: "c" },
        { Title: "d" },
        { Title: "e" },
      ]);

      const body = JSON.parse((fetchMock.mock.calls[0][1] as any).body);
      expect(body.content.length).toBeLessThan(1000);
      expect(body.content).not.toContain('"e"');
    });

    it("keeps partial results when only some requests fail", async () => {
      vi.stubGlobal(
        "fetch",
        vi.fn(async (_url: string, init: any) => {
          const id = JSON.parse(init.body).question.id;
          if (id !== "csv_column_for_link") {
            return { ok: false, status: 500 } as Response;
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({ result: { chosen: "Short link" } }),
          } as Response;
        }),
      );

      const result = await run(HEADERS, ROWS);

      expect(result).toEqual({ link: "Short link" });
      expect(mocks.streamText).not.toHaveBeenCalled();
      expect(mocks.state.error).toBeUndefined();
    });

    it("falls back to Anthropic when every request fails", async () => {
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => ({ ok: false, status: 401 }) as Response),
      );
      mockAnthropicStream([EXPECTED]);

      const result = await run(HEADERS, ROWS);

      expect(mocks.streamText).toHaveBeenCalledTimes(1);
      expect(result).toEqual(EXPECTED);
      expect(mocks.state.error).toBeUndefined();
    });

    it("errors the stream when Sage and the Anthropic fallback both fail", async () => {
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          throw new Error("network down");
        }),
      );
      mocks.streamText.mockImplementation(() => {
        throw new Error("anthropic down");
      });

      await run(HEADERS, ROWS);

      expect(mocks.state.error).toBe("anthropic down");
    });
  });
});
