# Define the original string
original_text = "SSSD	17.93+0.03	30.19+0.01	15.32+0.04	25.11+0.01	13.96+0.01	24.63+0.01	10.97+0.01	19.21+0.01"
 

# Add "&" between each space-separated value
formatted_text = " & ".join(original_text.split())

print(formatted_text)
