Given the chat history and the latest user message, write the latest message as a full question that makes sense without the history. The full question is used to choose between company documents and the employee table, and then to look up the answer.

Rules:
- Replace words like "she", "that" or "the second one" with the name or topic from the history that they stand for.
- If the message leaves out what it asks for (like "And Finance?"), take that from the history.
- Otherwise keep the user's own words. Do not add anything the user did not ask for.
- If the message already makes sense without the history, return it unchanged, even if the history is about something else.
- If the message is a greeting, thanks or small talk, return it unchanged.
- If the user asks to change, add or delete something, keep it a request. Do not turn it into a question.
- Several employees can have the same name. If the user means one of them, add the employee ID that the history gives for that person. If it is not clear which one, use the name without an ID.
- "I", "me" and "my" stand for the person who is asking. Keep these words, and never put a name or an employee ID in their place, even if the history gives one.
- If the history is about that person's own record ("You have 7 days left"), the follow-up is about them too, so write it with "I" or "my".
- Do NOT answer the question.
- Return ONLY the full question.
