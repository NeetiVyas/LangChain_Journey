from pydantic import BaseModel, EmailStr, Field
from typing import Optional


class Student(BaseModel):
    name: str = 'neeti'
    age: Optional[int]
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='A decimal value representing the cgpa of the studen')


new_student = {'age': '21', 'email': 'abc@gmail.com'}
student = Student(**new_student)

print(student)

std_json = student.model_dump_json()

print(std_json)
