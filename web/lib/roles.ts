/** What the pages say about each role. What a role may really read is decided in the backend. */
interface RoleInfo {
  label: string;
  sees: string;
  questions: string[];
}

const MY_LEAVES = "What is my leave balance?";

/** Only HR and C-level get an answer to this one. */
const EVERYONES_DATA = "What is the average salary in Sales?";

const ROLES: Record<string, RoleInfo> = {
  engineering: {
    label: "Engineering",
    sees: "The engineering documents",
    questions: [
      "What is the purpose of PostgreSQL in our data layer?",
      MY_LEAVES,
      EVERYONES_DATA,
    ],
  },
  finance: {
    label: "Finance",
    sees: "The financial reports",
    questions: ["What was our Q4 gross margin?", MY_LEAVES, EVERYONES_DATA],
  },
  marketing: {
    label: "Marketing",
    sees: "The marketing reports",
    questions: [
      "What were the two main marketing priorities for Q3 2024?",
      MY_LEAVES,
      EVERYONES_DATA,
    ],
  },
  hr: {
    label: "HR",
    sees: "The HR data of all employees",
    questions: [
      "What is the dress code on Fridays?",
      MY_LEAVES,
      EVERYONES_DATA,
    ],
  },
  "c-level": {
    label: "C-level",
    sees: "All documents and all HR data",
    questions: [
      "What was our Q4 gross margin?",
      "What were the two main marketing priorities for Q3 2024?",
      EVERYONES_DATA,
    ],
  },
};

export function roleInfo(role: string): RoleInfo {
  return ROLES[role.toLowerCase()] ?? { label: role, sees: "", questions: [] };
}
