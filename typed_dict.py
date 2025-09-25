from typing import TypedDict


class Person(TypedDict):
    name: str
    age: int


new_dict: Person = {'name': 'Neeti', 'age': 21}

print(new_dict)
