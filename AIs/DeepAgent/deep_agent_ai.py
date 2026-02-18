"""
DeepAgent AI - LLM-powered Monopoly player using LangChain Deep Agents.

Env vars: MONOPOLY_LLM_MODEL (default: anthropic:claude-3-5-haiku-20241022)
"""
import os, re
from monopyly import *
from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from langgraph.checkpoint.memory import MemorySaver

DEAL_SKILL = """\
---
name: deal-eval
description: Use this skill to evaluate deal proposals from other players.
---

# Deal Evaluation
1. Accept deals that give you a complete set — value at 3-5x individual price.
2. Reject deals that give opponent a complete set unless they massively overpay.
3. Stations ~£200ea, utilities ~£150ea.
4. Never drop below £200 cash after a deal.
5. Set cash limits conservatively.
"""

BUY_PROPERTY_SKILL = """\
---
name: buy-property
description: Use this skill to evaluate buying properties.
---

# Buy Property
1. Buy properties that give you a complete set — value at 3-5x individual price.
2. Reject deals that give opponent a complete set unless they massively overpay.
"""

SYSTEM_PROMPT = """\
You are playing Monopoly (UK/London edition). Your goal is to WIN.

You have access to planning, filesystem, and skills.
- Use write_todos to plan your strategy for complex decisions.
- Check /skills/ for specialized guidance for deal evaluation when a deal is proposed to you or for buying properties decisions.

When asked a game decision, answer DIRECTLY with ONLY the requested format after planning.
Do NOT use subagents.

Strategy tips:
- Complete property sets let you build houses for much higher rent.
- ORANGE and RED are the most landed-on sets.
- Keep £200-400 cash reserve to avoid bankruptcy.
- Stations are valuable — all 4 gives £200 rent.
- Build houses aggressively once you have a complete set.
- Mortgage cheap single properties first when you need cash.
Property names must match EXACTLY as shown in the game state.
"""


def serialize(game_state, player):
    """Serialize game state into a compact text block."""
    board = game_state.board
    sq = board.squares[player.state.square]
    lines = [
        f"YOU: {player.name} | Cash: £{player.state.cash} | "
        f"Position: {sq.name} | Net worth: £{player.net_worth}"
    ]

    if player.state.is_in_jail:
        lines.append(f"  IN JAIL (turn {player.state.number_of_turns_in_jail}/3)")
    if player.state.number_of_get_out_of_jail_free_cards > 0:
        lines.append(f"  GOOJF cards: {player.state.number_of_get_out_of_jail_free_cards}")

    if player.state.properties:
        props = []
        for p in sorted(player.state.properties, key=lambda x: x.name):
            tag = ""
            if p.is_mortgaged:
                tag += "[M]"
            if isinstance(p, Street) and p.number_of_houses > 0:
                tag += f"[{p.number_of_houses}h]"
            props.append(f"{p.name}({p.property_set}){tag}")
        lines.append(f"  Your properties: {', '.join(props)}")

    if player.state.owned_unmortgaged_sets:
        lines.append(
            f"  Complete sets: "
            + ", ".join(str(s) for s in player.state.owned_unmortgaged_sets)
        )

    for other in game_state.players:
        if other is player:
            continue
        oprops = ", ".join(p.name for p in other.state.properties) or "none"
        lines.append(
            f"OPPONENT {other.name}: Cash=£{other.state.cash} | Props: {oprops}"
        )

    return "\n".join(lines)


class DeepAgentAI(PlayerAIBase):

    def __init__(self):
        model = os.environ.get("MONOPOLY_LLM_MODEL", "anthropic:claude-3-5-haiku-20241022")
        self._checkpointer = MemorySaver()
        self._thread_id = "game-0"
        self._seeded = False
        self._skill_files = {
            "/skills/deal-eval/SKILL.md": create_file_data(DEAL_SKILL),
            "/skills/buy-property/SKILL.md": create_file_data(BUY_PROPERTY_SKILL),
        }
        self.agent = create_deep_agent(
            model=model,
            system_prompt=SYSTEM_PROMPT,
            skills=["/skills/"],
            checkpointer=self._checkpointer,
        )

    def get_name(self):
        return "DeepAgent"

    def start_of_game(self):
        self._thread_id = f"game-{os.urandom(4).hex()}"
        self._seeded = False

    def _ask(self, prompt):
        try:
            payload = {"messages": [{"role": "user", "content": prompt}]}
            if not self._seeded:
                payload["files"] = self._skill_files
                self._seeded = True
            result = self.agent.invoke(
                payload,
                config={"configurable": {"thread_id": self._thread_id}},
            )
            for msg in reversed(result["messages"]):
                if hasattr(msg, "content") and msg.content and msg.content.strip():
                    return msg.content.strip()
            return ""
        except Exception:
            return ""

    def _resolve(self, board, name):
        try:
            sq = board.get_square_by_name(name.strip())
            return sq if isinstance(sq, Property) else None
        except Exception:
            return None

    def _first_int(self, text, default=0):
        m = re.search(r"\d+", text)
        return int(m.group()) if m else default

    def landed_on_unowned_property(self, game_state, player, property):
        ctx = serialize(game_state, player)
        resp = self._ask(
            f"{ctx}\n\nYou landed on {property.name} "
            f"(set={property.property_set}, price=£{property.price}).\n"
            f"Reply BUY or PASS. Nothing else."
        )
        if "BUY" in resp.upper() and "PASS" not in resp.upper():
            return PlayerAIBase.Action.BUY
        return PlayerAIBase.Action.DO_NOT_BUY

    def property_offered_for_auction(self, game_state, player, property):
        ctx = serialize(game_state, player)
        resp = self._ask(
            f"{ctx}\n\n{property.name} (set={property.property_set}, "
            f"price=£{property.price}) is up for auction.\n"
            f"Reply with a single number: your bid in £. 0 = no bid."
        )
        bid = self._first_int(resp, 0)
        return max(0, min(bid, player.state.cash))

    def build_houses(self, game_state, player):
        if not player.state.owned_unmortgaged_sets:
            return []

        buildable = []
        for s in player.state.owned_unmortgaged_sets:
            if not s.can_build_houses:
                continue
            for p in s.properties:
                buildable.append(
                    f"{p.name} ({p.number_of_houses}h, £{p.house_price}/house)"
                )
        if not buildable:
            return []

        ctx = serialize(game_state, player)
        resp = self._ask(
            f"{ctx}\n\nYou can build houses on:\n"
            + "\n".join(f"  - {b}" for b in buildable)
            + "\n\nReply NONE to skip, or list builds as: "
            "PropertyName:NumHouses, PropertyName:NumHouses"
        )
        if "NONE" in resp.upper() or not resp.strip():
            return []

        board = game_state.board
        builds = []
        for part in resp.split(","):
            if ":" not in part:
                continue
            name, _, count = part.rpartition(":")
            prop = self._resolve(board, name)
            num = self._first_int(count, 0)
            if prop and isinstance(prop, Street) and num > 0:
                builds.append((prop, num))
        return builds

    def sell_houses(self, game_state, player):
        streets = [
            p for p in player.state.properties
            if isinstance(p, Street) and p.number_of_houses > 0
        ]
        if not streets:
            return []

        ctx = serialize(game_state, player)
        info = ", ".join(
            f"{s.name}({s.number_of_houses}h, sell=£{s.house_price // 2}/ea)"
            for s in streets
        )
        resp = self._ask(
            f"{ctx}\n\nYou need money. Streets with houses: {info}\n"
            "Reply NONE to skip, or: PropertyName:NumToSell, PropertyName:NumToSell"
        )
        if "NONE" in resp.upper() or not resp.strip():
            return []

        board = game_state.board
        sales = []
        for part in resp.split(","):
            if ":" not in part:
                continue
            name, _, count = part.rpartition(":")
            prop = self._resolve(board, name)
            num = self._first_int(count, 0)
            if prop and isinstance(prop, Street) and num > 0:
                sales.append((prop, num))
        return sales

    def mortgage_properties(self, game_state, player):
        mortgageable = [
            p for p in player.state.properties
            if not p.is_mortgaged
            and not (isinstance(p, Street) and p.number_of_houses > 0)
        ]
        if not mortgageable:
            return []

        ctx = serialize(game_state, player)
        info = ", ".join(
            f"{p.name}(value=£{p.mortgage_value})" for p in mortgageable
        )
        resp = self._ask(
            f"{ctx}\n\nYou may need cash. Mortgageable: {info}\n"
            "Reply NONE to skip, or list property names separated by commas."
        )
        if "NONE" in resp.upper() or not resp.strip():
            return []

        board = game_state.board
        return [
            prop for name in resp.split(",")
            if (prop := self._resolve(board, name)) is not None
        ]

    def unmortgage_properties(self, game_state, player):
        mortgaged = [p for p in player.state.properties if p.is_mortgaged]
        if not mortgaged or player.state.cash < 200:
            return []

        ctx = serialize(game_state, player)
        info = ", ".join(
            f"{p.name}(cost=£{int(p.mortgage_value * 1.1)})" for p in mortgaged
        )
        resp = self._ask(
            f"{ctx}\n\nMortgaged properties: {info}\n"
            "Reply NONE to skip, or list property names to unmortgage."
        )
        if "NONE" in resp.upper() or not resp.strip():
            return []

        board = game_state.board
        return [
            prop for name in resp.split(",")
            if (prop := self._resolve(board, name)) is not None
        ]

    def get_out_of_jail(self, game_state, player):
        has_card = player.state.number_of_get_out_of_jail_free_cards > 0
        ctx = serialize(game_state, player)
        resp = self._ask(
            f"{ctx}\n\nYou are in jail. Cash=£{player.state.cash}. "
            f"GOOJF card: {'Yes' if has_card else 'No'}.\n"
            f"Reply exactly one of: BUY_WAY_OUT, "
            f"{'PLAY_CARD, ' if has_card else ''}STAY"
        )
        resp = resp.upper()
        if "BUY_WAY_OUT" in resp:
            return PlayerAIBase.Action.BUY_WAY_OUT_OF_JAIL
        if "PLAY_CARD" in resp and has_card:
            return PlayerAIBase.Action.PLAY_GET_OUT_OF_JAIL_FREE_CARD
        return PlayerAIBase.Action.STAY_IN_JAIL

    def propose_deal(self, game_state, player):
        # Keep deals simple for now — skip.
        return None

    def deal_proposed(self, game_state, player, deal_proposal):
        ctx = serialize(game_state, player)
        offered = ", ".join(p.name for p in deal_proposal.properties_offered) or "none"
        wanted = ", ".join(p.name for p in deal_proposal.properties_wanted) or "none"
        resp = self._ask(
            f"{ctx}\n\nDeal from {deal_proposal.proposed_by_player.name}:\n"
            f"  They offer you: {offered}\n  They want from you: {wanted}\n"
            f"  Cash they offer up to: £{deal_proposal.maximum_cash_offered}\n"
            f"  Cash they want at least: £{deal_proposal.minimum_cash_wanted}\n"
            "Check /skills/deal-eval/SKILL.md then reply:\n"
            "REJECT or ACCEPT MAX_OFFERED=X or ACCEPT MIN_WANTED=X"
        )
        resp_upper = resp.upper()
        if "ACCEPT" in resp_upper:
            kw = {}
            if "MAX_OFFERED" in resp_upper:
                kw["maximum_cash_offered"] = self._first_int(resp_upper.split("MAX_OFFERED")[-1])
            if "MIN_WANTED" in resp_upper:
                kw["minimum_cash_wanted"] = self._first_int(resp_upper.split("MIN_WANTED")[-1])
            return DealResponse(DealResponse.Action.ACCEPT, **kw)
        return DealResponse(DealResponse.Action.REJECT)

    def pay_ten_pounds_or_take_a_chance(self, game_state, player):
        resp = self._ask(
            f"Cash=£{player.state.cash}. Pay a £10 fine or take a Chance card?\n"
            "Reply PAY or CHANCE."
        )
        if "CHANCE" in resp.upper():
            return PlayerAIBase.Action.TAKE_A_CHANCE
        return PlayerAIBase.Action.PAY_TEN_POUND_FINE

    def players_birthday(self):
        return "Happy Birthday!"
