import random

def roll_dice(sides=6, count=1):
    return [random.randint(1, sides) for _ in range(count)]

def random_word():
    words = ["apple", "banana", "cherry", "date", "elderberry"]
    return random.choice(words)

if __name__ == "__main__":
    print("Dice rolls:", roll_dice(6, 3))
    print("Random number:", random.randint(1, 100))
    print("Random word:", random_word())
    print("Random float:", round(random.random(), 4))
