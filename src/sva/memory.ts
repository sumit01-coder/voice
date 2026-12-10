/** In-memory conversation history management ported from SVA memory/conversation.py. */

export type Role = 'user' | 'assistant';

export interface ConversationTurn {
  role: Role;
  text: string;
}

export class ConversationMemory {
  readonly maxTurns: number;
  private turns: ConversationTurn[] = [];

  constructor(maxTurns = 20) {
    if (maxTurns <= 0) {
      throw new Error('maxTurns must be positive');
    }
    this.maxTurns = maxTurns;
  }

  addTurn(role: Role, text: string): void {
    this.turns.push({ role, text: text.trim() });
    if (this.turns.length > this.maxTurns) {
      this.turns.shift();
    }
  }

  getTurns(): ConversationTurn[] {
    return [...this.turns];
  }

  formatContext(): string {
    const lines = this.turns.map((t) => `${t.role}: ${t.text}`);
    lines.push('assistant:');
    return lines.join('\n');
  }

  clear(): void {
    this.turns = [];
  }

  get length(): number {
    return this.turns.length;
  }
}
