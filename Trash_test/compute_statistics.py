import math

def calculate_mean(numbers):
    return sum(numbers) / len(numbers)

def calculate_variance(numbers, mean):
    return sum((x - mean) ** 2 for x in numbers) / len(numbers)

def calculate_standard_deviation(variance):
    return math.sqrt(variance)

# Input: five numbers
numbers = [288.4755929149946, 289.27017012087697, 273.20676323774103, 284.3554851901243, 284.7380851154938]
#numbers = [math.sqrt(i) for i in numbers]
# for i in range(5):
#     num = float(input(f"Enter number {i+1}: "))
#     numbers.append(num)

# Calculate mean, variance, and standard deviation
mean = calculate_mean(numbers)
variance = calculate_variance(numbers, mean)
standard_deviation = calculate_standard_deviation(variance)

# Display the results
print(f"Mean: {mean}")
print(f"Variance: {variance}")
print(f"Standard Deviation: {standard_deviation}")
