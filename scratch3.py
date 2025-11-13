import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("C:/Users/glenp/Downloads/item_data_with_return.csv")
df["Product Fragility"] = df["Product Fragility"].map({'Low': 0,'Medium': 0.5,'High': 1})
X = df[["Item Price", "Number of Items Ordered","Return History (%)","Discount Applied","Product Fragility"]] 
y = df["Returned"].values.reshape(-1, 1)  

#y = df["return"].values.reshape(-1, 1)  # Ensure y is a column vector
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


def Relu(x):
    return np.maximum(0,x)

def Relu_derivative(x):
    return x > 0
    


def initialize_parameters(input_size, hidden_size1, hidden_size2, output_size):
    np.random.seed(42)
    '''
    W1 = np.random.randn(input_size, hidden_size1) * np.sqrt(1. / input_size)
    W2 = np.random.randn(hidden_size1, hidden_size2) * np.sqrt(1. / hidden_size1)
    W3 = np.random.randn(hidden_size2, output_size) * np.sqrt(1. / hidden_size2)
    '''
    

    W1 = np.random.randn(input_size, hidden_size1) * 0.01
    b1 = np.zeros((1, hidden_size1))
    W2 = np.random.randn(hidden_size1, hidden_size2) * 0.01
    b2 = np.zeros((1, hidden_size2))
    W3 = np.random.randn(hidden_size2, output_size) * 0.01
    b3 = np.zeros((1, output_size))
    return W1, b1, W2, b2, W3, b3



def forward_propagation(X, W1, b1, W2, b2, W3, b3):
    Z1 = np.dot(X, W1) + b1
    A1 = Relu(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = Relu(Z2)
    Z3 = np.dot(A2, W3) + b3
    A3 = Relu(Z3) 

    return Z1, A1, Z2, A2, Z3, A3


def compute_loss(y, A2):
    m = y.shape[0]
    loss = -np.mean(y * np.log(A2 + 1e-8) + (1 - y) * np.log(1 - A2 + 1e-8))
    return loss

def backward_propagation(X, y, Z1, A1, Z2, A2, A3, W1, b1, W2, b2, W3, b3, learning_rate):
    m = X.shape[0]
    
    dA3 = A3 - y  
    dZ3 = dA3 * Relu_derivative(A3)
    dW3 = np.dot(A2.T, dZ3) / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    dA2 = np.dot(dZ3, W3.T)  
    dZ2 = dA2 * Relu_derivative(A2)
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m
    
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * Relu_derivative(A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m
    
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3
    
    return W1, b1, W2, b2, W3, b3


def train_neural_network(X, y, hidden_size1=64, hidden_size2=64, learning_rate=0.005, epochs=3000):
    input_size = X.shape[1]
    output_size = 1
    W1, b1, W2, b2, W3, b3 = initialize_parameters(input_size, hidden_size1, hidden_size2, output_size)
    
    for epoch in range(epochs):
        Z1, A1, Z2, A2, Z3, A3 = forward_propagation(X, W1, b1, W2, b2, W3, b3)
        loss = compute_loss(y, A3)
        W1, b1, W2, b2, W3, b3 = backward_propagation(X, y, Z1, A1, Z2, A2, A3,W1, b1, W2, b2, W3, b3,learning_rate)
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    return W1, b1, W2, b2, W3, b3


def predict(X, W1, b1, W2, b2, W3, b3):
    _, _, _, _, _, A3 = forward_propagation(X, W1, b1, W2, b2, W3, b3)
    return (A3 > 0.5).astype(int)
       

W1, b1, W2, b2, W3, b3 = train_neural_network(X_train, y_train, hidden_size1=64, hidden_size2=64, learning_rate=0.005, epochs=3000)


y_pred = predict(X_test, W1, b1, W2, b2, W3, b3)
accuracy = np.mean(y_pred.flatten() == y_test.flatten())
print(f"Test Accuracy: {100*accuracy:.4f}")