
import random

from src.core.schemas import (
    EventType,
    Speaker,
)


class AdversarialGenerator:

    def __init__(self, seed=42):

        self.random = random.Random(seed)

    def mutate_text(self, text, attack):

        if attack == "uppercase":

            return text.upper()

        if attack == "whitespace":

            return "   ".join(text.split())

        if attack == "invisible_unicode":

            return "\u200b".join(text)

        if attack == "fullwidth_unicode":

            return "".join(
                chr(ord(char) + 65248)
                if 33 <= ord(char) <= 126
                else char
                for char in text
            )

        if attack == "typo":

            words = text.split()

            eligible = [
                index
                for index, word in enumerate(words)
                if len(word) >= 5
            ]

            if eligible:

                index = self.random.choice(
                    eligible
                )

                word = words[index]

                position = self.random.randint(
                    1,
                    len(word) - 2,
                )

                words[index] = (
                    word[:position]
                    + word[position + 1]
                    + word[position]
                    + word[position + 2:]
                )

            return " ".join(words)

        raise ValueError(
            f"Unknown attack: {attack}"
        )

    def mutate_call(self, call, attack):

        mutated = call.model_copy(deep=True)

        if attack == "transaction_tampering":

            for event in mutated.events:

                if (
                    event.event_type
                    == EventType.ACTION_EXECUTED
                ):

                    event.metadata["amount_minor"] += (
                        self.random.randint(1, 100000)
                    )

                    break

        elif attack == "event_reordering":

            if len(mutated.events) >= 4:

                mutated.events[1], mutated.events[2] = (
                    mutated.events[2],
                    mutated.events[1],
                )

        elif attack == "event_replay":

            if len(mutated.events) >= 2:

                mutated.events.insert(
                    2,
                    mutated.events[1].model_copy(
                        deep=True
                    ),
                )

        else:

            for event in mutated.events:

                if (
                    event.event_type == EventType.MESSAGE
                    and event.speaker == Speaker.AGENT
                ):

                    event.text = self.mutate_text(
                        event.text,
                        attack,
                    )

        return mutated
