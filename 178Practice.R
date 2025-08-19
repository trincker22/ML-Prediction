library(fixest)
library(tidyverse)
library(mlbench)

rm(list = ls())
set.seed(123)

#setting number of observations 
n <- 300


#generating RVS
x1 <- rnorm(n)
x2 <- rnorm(n)
x3 <- rnorm(n)
e  <- rnorm(n)

# make into data frame 
X <-cbind(rep(1,n), x1, x2, x3)

B <- c(1, 0, 2, 1)

#create Y variable based on true B, plus an error term 
Y <- X %*% B + e 

data <- cbind(Y,X)

view(data)
# B* = (X'X)-1X'Y 
#ax=B 
beta_hat <- solve(t(X) %*% X, t(X) %*% Y) 
print(beta_hat)

model <- lm(Y ~ x1 + x2 + x3)

plot(Y ~ X[,2])

ggplot(data, aes(x=x1, y=V1))+ 
  geom_point()+ 
  geom_smooth(method ="lm", se = FALSE)

## Week 4 DI 

data(BostonHousing)

#preview data
dim(BostonHousing)
head(BostonHousing)
view(BostonHousing)

# Here are the two models, 2 w/ more explanatory variables 
model1 <- lm(medv ~ dis + lstat, data = BostonHousing)
model2 <- lm(medv ~ crim + indus + age + dis + lstat, data = BostonHousing)

summary(model1)
summary(model2)

#some plots to just peek 
ggplot(BostonHousing, aes(x= dis, y=medv))+ 
  geom_point()+ 
  geom_smooth(method = "lm", se = FALSE)
ggplot(BostonHousing, aes(x= crim, y=medv))+ 
  geom_point()+ 
  geom_smooth(method = "lm", se = FALSE)
ggplot(BostonHousing, aes(x= lstat, y=medv))+ 
  geom_point()+ 
  geom_smooth(method = "lm", se = FALSE)

#set obs 
n <-nrow(BostonHousing)
percent <- 0.8 # percent obs in training set 
set.seed(123) # always set seed before so it is replicable 

# create train and test vectors 
train <-sample(1:n < percent * n) # ( 1 to n < 80% of n). This is a useful way to do it bc n is a natural number and might not necessarily be divisible by 1/p 
test <- !train #! is negation or complement of. In stata, written as != 

# more on the train vector assignment: first, (1:n < percent *n) starts at 1 and runs through the rows of the sample 
# at each n index, it compares to %*n. for ex, if n=100 and %=80. then it will do 1<80, 2<80, 3<80. When the inequality 
# is true, it returns T and vice versa. So we end up with a vector [T, T, T, T ... F, F, F]. Then, the sample command 
# takes the vector and randomizes the order. So no more than 80% of the vector is T, but the distribution of T and F 
# is random. Then, the test vector assignment uses negation (!) of train, so the truth value of each vector 
# element is flipped. train =[T, F, T] test = [F, T, F]

# Cross Validation: pick some percentage of the data to train, and then test with the other portion. 
# K-Fold Cross Validation (CV): Break your data into K subgroups, say 4. In first fold, take 1,2,3 as training and test w 4. In second, take 2,3,4 and 
# test with 1. 

# train using only training data 
#to subset data, you would use data= dataframe[rowcondition, columncondidition]. Here, we are restricting the rows 
# to just where train is true. there is no restriction on the columns we use, though this is done implicitly through 
# exclusion of some regressors
m1 <- lm(medv ~ dis + lstat, data = BostonHousing[train,])
m2 <- lm(medv ~ crim + indus + age + dis + lstat, data = BostonHousing[train,])


print(paste0("MSE Model 1:", round(mean(m1$residuals^2), 2)))
print(paste0("MSE Model 2:", round(mean(m2$residuals^2), 2)))

# When we add more covariates, TRAINING MSE will always decrease 

# Now let us try on testing data. predict function: we are using the model we just coded in, B estimates, and then seeing how far the test data is from 
#our estimates in the former model. Now choosing test as the data subset.
# the predict function takes your model (which has found B coefficient values) it will give Y^ based on B(real x1) 
# + B(realX2), etc. so this is your prediction of the dependent variable based on all covariates. 
# the syntax of predict is predict(object/model, additional conditions on data). Here we are using newdata, because this 
# is basically designed to assess model accuracy on a test set. So, newdata must have the same column names. 
# if you need to rename a column, use 
# data <- data %>%  
# rename(new_name = old_name)

pr1 <- predict(m1, newdata = BostonHousing[test,])
pr2 <- predict(m2, newdata = BostonHousing[test,])

# because the goal is to get the MPSE, we will need to compare our predicted values with the true Yis. But, because 
# we used the test subset for the prediction, we also want the appropriate subset of the Yis. 
# First, using dataframe$colname subsets the data so we are only looking at one column: now it is a col vector 
#Next, we only want the entries where the Test vector has the element T. The brackets, like before, allow us to 
# subset that. Except instead of [rowcondition, colcondition] it is just row condition bc there is only one col. 
y_test <- BostonHousing$medv[test]

# this does (Y^-Yi)^2
print(paste0("MPSE Model 1", round(mean(pr1 - y_test)^2, 2)))
print(paste0("MPSE Model 2", round(mean(pr2 - y_test)^2, 2)))

# paste0 is a function that concatenates variables. so if you do paste0( x1, x2, x3), it will print "x1 x2 x3"
# next, the round function. round(numeric input, # of decimal places). here we wanted 2 decimal places so it is 
# round(MSE formula, 2). MSE output will be xxx.xx format 

#Now, let's run it multiple times with K fold validation. We're going to break it up and run 5 times 

# this is the best way to set row index because it is completely dependent on the relevant condition 
n <- nrow(BostonHousing)
k <- 5 #this is the number of folds 
set.seed(512)
# this is randomly breaking up our data into 5 groups 
id <- sample(rep(1:k,length = n)) 
# this is generating a sequence. The sequence will repeat the values 1,2,3,4,5 and then start over again 
# until the vector has a length of n. Then, the sample function will randomly reorder the vector. This 
# gives us subsets of roughtly equal size that are randomly assigned into their group. the final id 
#vector will read something like [2,5,1,2,3,5,4,...]

# here we are creating an empty vector with a length equal to the number of folds, or times we will run 
# the validation. This will store the MPSE values so that later we can average them and compare efficency
# rn because they are empty, the vector is just [NA, NA, NA, NA, NA]
mspe1 <- vector(length = k)
mspe2 <- vector(length = k)

# we are running k times(now set to 5), where f is the index of a single run
for(f in 1:k){
  test <- (id == f) # f is going to run 1-5, just like the group ids we created earlier. 
  # so, when it is group 1 turn, it will be the test vector, and all other groups will train the model. 
  # the test vector will contain only T/F values, depending on whether the index of the for loop is equal to 
  # the assigned group value
  train <- (id != f)
  
  m1 <- lm(medv ~ dis + lstat, data = BostonHousing[train,])
  m2 <- lm(medv ~ crim + indus + age + dis + lstat, data = BostonHousing[train,])
  
  pred1 <- predict(m1, newdata = BostonHousing[test,])
  pred2 <- predict(m2, newdata = BostonHousing[test,])
  
  y_test <- BostonHousing$medv[test]
  # see earlier version for explanations of code above
  
  
  # this is going to store the MPSE value in the mspe vector that we created before. we used the [f] subset
  # to order how it writes mpse into that vector; when we use group 1 as test, the mpse will be written 
  # into the first row of that vector, etc. 
  mspe1[f] <-mean((y_test -pred1)^2)
  mspe2[f] <-mean((y_test -pred2)^2)
} 


# finally, our mpse vectors are full with squared residuals from 5 randomly assigned different test values
# from randomly selected test groups. now we are going to take the average of thos vectors to decide which 
# model has the lower test mse. 
print(paste0("MSPE average model 1: ", round(mean(mspe1), 2)))
print(paste0("MSPE average model 2: ", round(mean(mspe2), 2)))

# model 1 wins! I tried on a few other seeds and got the same result


## Week 5 DI 

# the lambda value allows us to weight the (sum B^2) term relative to our usual minimization 
# function, essentially pushing out B values towards 0. This is tuning so that we do not 
# overfit the data. Then, use CV to test for best value of lambda 

# the function glmnet() allows us to do ridge regression or lasso: there is an additional 
# parameter alpha, that when we set to 0, creates the RR. RR can get B estimates arbitrarily 
# close to 0 while non-zero alpha allows lasso to send some values to 0 (eliminate poorly predictive 
# features). FOR RR, alpha =0!

# cv.glmnet() is a function that runs the cross validation for us, but we need to generate 
# an independent matrix of Xs and a vector of the Ys. 

library(glmnet)

data("mtcars")
?mtcars
view(mtcars)

# generating the x matrix and the y vector 
# we started with a data frame, but this can contain factor or string variables 
# the glm model doesn't know what to do with the characters, it needs a matrix containing 
# only numbers to run the appropriate functions. so, we put a column restriction on the data
# frame : dataframe[row restriction (none, we want all rows), c("var", "var", "var" )]: binding
# together our col restrictions into a nx3 matrix. the same logic is used for creating the y vector
x_var <- data.matrix(mtcars[, c("hp", "wt", "drat")])
y_var <-(mtcars[,"mpg"])

# looking to see relationships 
ggplot(mtcars, aes(y=mpg, x=hp))+ 
  geom_point()
ggplot(mtcars, aes(y=mpg, x=wt))+ 
  geom_point()

# This creates a sequence 10^2, 10^1.9, 10^1.8, 10^1.7 ... until 10^-2 
# ranges from 100 to 1/100 (positive real number)
# seq(from = x, to = y, by = z)
lambda_seq <- 10^seq(2, -2, by = -.1)
set.seed(613)

# finding the best lambda vaue using cross validation. We provide a sequence of lambdas so it 
# can test each of them. Next, when using glmnet, we run with out lambda.min value 
# this function finds the best value of lambda using interpolation. That is, it uses the sequence
# of values that we gave it for lambda, and then it will find an area between 2 that appears 
# to minimize MSE. Then it circles in on that area to identify the precise value of the very 
# best lambda by testing additional values. So, it will most likely return a lambda.min value 
# that we did not input in the lambda_seq vector 
# cv.glmnet defaults to 10 folds of cross validation 
rr_cv <- cv.glmnet(x_var, y_var, alpha=0, lambda = lambda_seq)

best_lambda_mse <- rr_cv$cvm[rr_cv$lambda == rr_cv$lambda.min]
best_lambda <- rr_cv$lambda.min


# this is a plot on the ln scale. y= e^x power? Because we inputted in terms of 10^x, a log base 
# 10 scale would give us a range between 2 and -2, like we specified in the sequence. ie, 
# 100=10^x, x=2. But with e base, 100= e^4.2...
plot(rr_cv)
# this shows us all of the values of lambda that the cv.glmnet function tested. As we can see, 
# it did all values that we gave it, plus extra surrounding .5 as it circled in on the MSE min
rr_cv$lambda

best_rr <- glmnet(x_var, y_var, alpha=0, lambda = best_lambda)

#this gives us our beta estimates 
coef(best_rr)
#Youtube StatQuest Ridge Regression 

plot(rr_cv$glmnet.fit, xvar="lambda")

n <- nrow(x_var)
k <- 10
id <- sample(rep(1:k, length.out = n))  #setting 10 fold CV, assigning random ids to all observations

mspe <- vector(length = k) # creating the mspe vector to write in w later MSE values. will have 10 obs 

# for f (index), running 1-10 
for(f in 1:k) {
  test <- (id == f)  # this gives a T or F value for each obs, depending on if it is in the id group = to the index of the current loop
  train <- !test     # this gived the opposite truth value of the test set 
  
  # now, even though we already ran glmnet before w our best lambda, we are still looking to find our best B estimates and train repeatedly on the 
  # same lambda to see which WHOLE MODEL minimizes mse. Hence, we are going to retrain the model in each loop 
  ridge_model <- glmnet(x_var[train, ], y_var[train], alpha = 0, lambda = best_lambda)
  
  # now we are predicting our test set using the model we just made with training data. syntax predict(object, newdata =  )
  pred <- predict(ridge_model, newx = x_var[test, ])  # Predict for the test set
  
  # this is a vector of the true Y values on the test set, so that we can compare those to our estimates we made with predict function
  y_test <- y_var[test]
  
  # Finally, writing in our MSE to element f of the mpse vector 
  mspe[f] <- mean((y_test - pred)^2)
}

# this is averaging the MSE across the entries of vector mpse, so it is the averae mse after 10 fold cross validation
print(round(mean(mspe), 2))


ols_cars <- feols(mpg ~ hp + wt + drat, vcov = "hetero", data = mtcars)
mean((ols_cars$residuals)^2)

# soooo as it turns out the OLS model does a better job at minimizing MSE

set.seed(612)
lambda_seq1 <- 10 ^seq(-2, 2, by=0.1)

cv_rr <- cv.glmnet(x_var, y_var, alpha=0, lambda= lambda_seq1)
cv_rr$cvm[cv_rr$lambda==cv_rr$lambda.min]


best2 <- cv_rr$lambda.min
best2

plot(cv_rr)


n <-  nrow(x_var)
k <- 10 
id <- sample(rep(1:k, length.out = n))

mpse <- vector(length = k)

for(f in 1:k){ 
  test <- (id == f)
  train <- !test 
 
  rr_model <- glmnet(x_var[train,], y_var[train], alpha=0, lambda = best2)
  
  predi <- predict(rr_model, newx = x_var[test,])
  
  y_true <- y_var[test]
  
  mpse[f] <- mean((y_true- predi)^2)
}


print(mpse)
print(round(mean(mpse), 2))


# Week 6 DI 

# combinations: the number of different ways that we can pick r objects out of a set of n 
# This is denoted as (n,r) where n, the larger set, is on top. the formula for the number 
# of different possibilities is n!/r!(n-r)! 

# permutations, on the other hand is where we pick r elements out of the set n but the order 
#does matter, leading to significantly more potential combinations. the formula is n!/(n-r)!

  # now let's apply this to subset selection. If we have 100 variables and want to choose 10 best 
#predictors, it would be 100!/10!(90!)= 100*99*98..*90/ 10!


install.packages("MASS")
library(MASS)

#because this is a text file, we use read.table to read into R. header = TRUE tells R that the first row
# is the var names 
wine <- read.table("~/Downloads/wine-red.txt", header = TRUE)


colnames(wine)

x_vars <- wine[, -12]
quality <- wine[12]

# this gives us all possible quadratic terms with our 12 covariates: both the squared term and all 
# interactions. take col names a. 1.0.0.0.0 b. 1.0.1.0.0.0. c. 2.0.0.0.0. the first is var 1 as normal 
# b is var 1 interacted with var 3. c is var 1 squared. so the name indicates the degree of each variable
poly <- as.data.frame(cbind(poly(as.matrix(x_vars), degree = 2), quality))

# now we create the null model, which we will contrast against those that we make w subset selection 
null <- lm(quality ~ 1, data = poly)
full <- lm(quality ~., data = poly)

summary(null)
(mean(null$residuals^2))
(mean(full$residuals^2))

msenull <- mean((wine$quality - predict(null))^2)
msefull <- mean((wine$quality - predict(full))^2)
msenull
msefull

# forward & backward stepwise regressions 
# stepAIC(starting model, scope = list(lower = null model, upper = last model w all features), trace
# = FALSE (won't print all output), direction = "forward":stating with constant, ending w all features )
# scope can be defined with a formula, which we won't do- list allows you to give them just two models 
# to work off of, your upper and lower bound. This is how you collect objects (vs matrix/data frame, 
# wouldn't work)
forward_reg <- stepAIC(null, scope = list(lower = null, upper = full), trace = FALSE,
                       direction = "forward") 

backward_reg <- stepAIC(full, scope = list(lower = null, upper = full), trace = FALSE, 
                        direction = "backward")

summary(forward_reg)
summary(backward_reg)

# we want to merge together these vectors of coefficients into a single data frame 
# the coefficients here are not a matrix of literally every model it tested; it 
# is the output from the best model that the stepwise method was able to find. 
forward_coef <- forward_reg$coefficients
backward_coef <- backward_reg$coefficients
full_coef <- full$coefficients

# this creates a data frame with one column that says the variable, and the other 
# which prints the coefficient for that var
forward_coef <- as.data.frame(cbind(names(forward_coef),forward_coef))
backward_coef <- as.data.frame(cbind(names(backward_coef), backward_coef))
full_coef <- as.data.frame(cbind(names(full_coef),full_coef))

view(forward_coef)

combined <- merge(forward_coef, backward_coef, by = "V1", all = TRUE)
combined <- merge(full_coef, combined, by = "V1", all = TRUE)

view(combined)

forw <- lm(formula = quality ~ `0.0.0.0.0.0.0.0.0.0.1` + `0.1.0.0.0.0.0.0.0.0.0` + 
     `0.0.0.0.0.0.0.0.0.1.0` + `0.0.0.0.0.0.0.0.0.2.0` + `0.0.0.0.0.1.0.0.0.1.0` + 
     `0.0.0.0.0.0.1.0.0.0.0` + `0.0.0.0.0.0.0.0.1.0.0` + `0.0.0.0.1.0.0.0.0.0.0` + 
     `2.0.0.0.0.0.0.0.0.0.0` + `0.1.0.0.0.0.1.0.0.0.0` + `0.0.0.0.0.0.1.1.0.0.0` + 
     `0.0.0.1.0.1.0.0.0.0.0` + `0.0.1.0.0.0.0.0.0.0.0` + `0.0.0.0.0.2.0.0.0.0.0` + 
     `0.0.1.0.0.0.0.0.1.0.0` + `0.0.0.0.0.0.0.0.0.1.1` + `1.0.0.0.1.0.0.0.0.0.0` + 
     `0.0.0.0.0.1.0.0.0.0.0` + `0.1.0.0.0.1.0.0.0.0.0` + `0.0.0.0.0.0.0.0.2.0.0` + 
     `0.0.0.0.0.0.0.2.0.0.0` + `0.0.0.0.0.0.2.0.0.0.0` + `0.1.0.0.0.0.0.1.0.0.0` + 
     `0.1.1.0.0.0.0.0.0.0.0` + `0.0.0.0.1.1.0.0.0.0.0` + `0.0.1.0.0.0.0.1.0.0.0` + 
     `0.0.2.0.0.0.0.0.0.0.0`, data = poly)


backw <- lm(formula = quality ~ `2.0.0.0.0.0.0.0.0.0.0` + `0.1.0.0.0.0.0.0.0.0.0` + 
              `1.1.0.0.0.0.0.0.0.0.0` + `0.0.1.0.0.0.0.0.0.0.0` + `1.0.1.0.0.0.0.0.0.0.0` + 
              `0.1.1.0.0.0.0.0.0.0.0` + `0.0.0.0.1.0.0.0.0.0.0` + `1.0.0.0.1.0.0.0.0.0.0` + 
              `0.0.0.0.0.1.0.0.0.0.0` + `1.0.0.0.0.1.0.0.0.0.0` + `0.1.0.0.0.1.0.0.0.0.0` + 
              `0.0.0.0.1.1.0.0.0.0.0` + `0.0.0.0.0.2.0.0.0.0.0` + `0.0.0.0.0.0.1.0.0.0.0` + 
              `1.0.0.0.0.0.1.0.0.0.0` + `0.1.0.0.0.0.1.0.0.0.0` + `0.0.0.1.0.0.1.0.0.0.0` + 
              `1.0.0.0.0.0.0.1.0.0.0` + `0.0.1.0.0.0.0.1.0.0.0` + `0.0.0.0.1.0.0.1.0.0.0` + 
              `0.0.0.0.0.1.0.1.0.0.0` + `0.0.0.0.0.0.1.1.0.0.0` + `0.0.0.0.0.0.0.0.1.0.0` + 
              `0.1.0.0.0.0.0.0.1.0.0` + `0.0.1.0.0.0.0.0.1.0.0` + `0.0.0.0.0.0.0.1.1.0.0` + 
              `0.0.0.0.0.0.0.0.2.0.0` + `0.0.0.0.0.0.0.0.0.1.0` + `0.0.0.0.0.1.0.0.0.1.0` + 
              `0.0.0.0.0.0.1.0.0.1.0` + `0.0.0.0.0.0.0.0.0.2.0` + `0.0.0.0.0.0.0.0.0.0.1` + 
              `0.1.0.0.0.0.0.0.0.0.1` + `0.0.1.0.0.0.0.0.0.0.1` + `0.0.0.0.0.1.0.0.0.0.1` + 
              `0.0.0.0.0.0.1.0.0.0.1` + `0.0.0.0.0.0.0.1.0.0.1` + `0.0.0.0.0.0.0.0.1.0.1` + 
              `0.0.0.0.0.0.0.0.0.1.1` + `0.0.0.0.0.0.0.0.0.0.2`, data = poly)


summary(forw)
# Adjusted R-squared:  0.4093 
summary(backw)
# Adjusted R-squared:  0.4132 
# forward stepwise selection model appears to be better, although might benefit from 
# cross validation? 




## Week 7 DI 
rm(list = ls())

library(fixest)
library(tidyverse)
library(mlbench)
library(glmnet)

set.seed()
Y <- vector(length = nrow(wine))
Y <- wine$quality
class(Y)

wine <-read.table("~/Downloads/wine-red.txt")

lambda_seq <- exp(seq(-8, 2, by = 0.1))
summary(lambda_seq)


## we use cv.glmnet to find our best lambda. then, glmnet is used to find our COEFFICIENT ESTIMATES
# For lasso, alpha = 1
lasso <- cv.glmnet(x_vars, Y, alpha = 1, lambda = lambda_seq )
plot(lasso)
lambda_best <- lasso$lambda.min

lasso$cvm[lasso$lambda == lasso$lambda.min]
#[1] 0.4237336

lasso.best <- glmnet(x_vars, Y, alpha =1, lambda = lambda_best)

summary(lasso.best)
# how to return estimates from the model
print(paste0("Intercept: ", lasso.best$a0))
print(paste0("Coefficients: ", lasso.best$beta))

# Compare to linear model 
lin <- lm(quality ~., data = wine)
summary(lin)

# lets compare MSE & MPSE with linear vs lasso models 
mean((lin$residuals)^2)
#[1] 0.4167672
lasso$cvm[lasso$lambda == lasso$lambda.min]
#[1] 0.4237336
# linear is a bit better on TRAINING MSE 




# now lets compare to FSS/BSS 
poly_wine <- as.data.frame(cbind(poly(as.matrix(x_vars), degree = 2), quality))

null <- lm(quality ~1, data =poly_wine)
full <- lm(quality ~., data = poly_wine)

library(MASS)

forward <- stepAIC(null, scope= list(lower = null, upper = full), trace =FALSE, direction = "forward")
backward <- stepAIC(null, scope= list(lower = null, upper = full), trace =FALSE, direction = "backward")

#lasso$lambda.min does not equal ridge$lambda.min - different minimization problems! 
# do seperately when running both- start with cv.glmnet, get best lambda, plug into glmnet to get beta estimates 


## Discussion 8 
#polynomial regression/splines 

set.seed(123) # For reproducibility
x <- seq(-3, 3, length.out = 100)
# x will take 100 equally spaced values between -3 and 3 
y <- 2 + 3*x - 2*x^2 + rnorm(100, mean = 0, sd = 1.5)
# generating our outcome, which is a quadratic function of x plus a gaussian error 

# Create a data frame for easy plotting
data <- data.frame(x = x, y = y)
# data will have just an x col and a y col 

head(data)

ggplot(data = data, aes(x, y))+ 
  geom_point()+ 
  geom_smooth(method = "lm", formula = y~x, se = FALSE)

# fit a polynomial model 
poly2 <- lm(y ~ poly(x, 2), data = data)
# polynomial of x to degree 2
poly3 <- lm(y ~ poly(x, 3), data = data)
lin <- lm(y ~ x, data = data)
summary(poly2)
summary(poly3)
summary(lin)
# R^2 in lin is ~ 1/2 of that from poly2, poly3. cubic estimated 0 for B4 

pred_data <- data.frame(x = seq(min(x), max(x), length.out = 100))
# this is creating a data frame with just one vector, 100 entries that has the same range 
# as our original x. 

# now we are going to write predictions from those x values into the dataframe depending on the model
pred_data$linear <- predict(lin, newdata = pred_data)
pred_data$quadratic <- predict(poly2, newdata = pred_data)
pred_data$cubic <- predict(poly3, newdata = pred_data)
# the reason why we do this: poly2 for ex gives us estimates, coefficients, but it is an object and not 
# a column of data. In order to turn these models into something we can plot, use predict() to take x 
# values and get y mappings through your model. You don't necessarily need to do this with new data. 
# This would have also worked. 
# data$linear <- predict(lin, newdata = data)
# data$quadratic <- predict(poly2, newdata = data)
# data$cubic <- predict(poly3, newdata = data)
# ggplot(data, aes(x = x, y = y)) +
#   geom_point() +  # Scatter plot of original data
#   geom_line(aes(y = linear, color = "Linear"), size = 1) +
#   geom_line(aes(y = quadratic, color = "Quadratic"), size = 1) +
#   geom_line(aes(y = cubic, color = "Cubic"), size = 1) +
#   scale_color_manual(values = c("Linear" = "blue", "Quadratic" = "red", "Cubic" = "green")) 

ggplot(data = data, aes(x,y))+ 
  geom_point()+ 
  geom_line(data = pred_data, aes(x, y = linear, color = "red"))+ 
  geom_line(data = pred_data, aes(x, y = quadratic), color = "blue")+ 
  geom_line(data = pred_data, aes(x, y = cubic), color= "green")
# we can see that poly2= poly3 by their predictions

# model evaluation. two methods R^2 and AIC 
# i am going to use a loop bc i need practice writing this 
models <- list(linear= lin, 
               polynomial2= poly2,
               polynomial3= poly3)
modelev <- tibble(
  Model = names(models),
  R2 = sapply(models, function(mod) summary(mod)$r.squared), 
  AdjR2 = sapply(models, function(mod) summary(mod)$adj.r.squared),
  AIC = sapply(models, AIC)
)
modelev
# here we can see that poly2 & 3 have the same explanatory power, 
# but poly2 has a slightly better AIC because it is estimated with one 
# less parameter. 
# AIC includes a regressor penalty while R2 does not. adj r^2 would have
# a penalty (here it appears insignificant)


# Splines 
par(mfrow = c(1, 1))

# Create more complex non-linear data
set.seed(456)
x_spline <- seq(0, 10, length.out = 200)
y_spline <- sin(x_spline) + 0.5*x_spline + rnorm(200, mean = 0, sd = 0.4)
# sin introduces oscilation, plus upward trend, and a gaussian error
spline_data <- data.frame(x = x_spline, y = y_spline)
# df has just x and y the classics :) 

ggplot(spline_data, aes(x, y))+ 
  geom_point()+ 
  geom_smooth(method = "lm", color = "blue")+ 
  geom_smooth(method = "loess", color = "red")

# geom_smooth is the kind of low effort way to get a curve in using some method, 
# but really not a lot of control over parameters. If you are trying to plot a particular 
# model you 1. df$modpred <- predict(model, data = whatever ) 2. geom_line(data = df, aes(y = modpred))


# now going to write up a few basic poly models and a few splines 

poly3 <- lm(y ~ poly(x, 3), data = spline_data)
poly5 <- lm(y ~ poly(x, 5), data = spline_data)
poly10 <- lm(y ~ poly(x, 10), data = spline_data)

# now let's plot this 
pred_spline <- data.frame(x = seq(min(x_spline), max(x_spline), length.out= 200))
# this is our x inputs, which has 200 evenly spaced observations between 
# prespecified x max and x min 

pred_spline$poly3 <- predict(poly3, newdata = pred_spline)
pred_spline$poly5 <- predict(poly5, newdata = pred_spline)
pred_spline$poly10 <- predict(poly10, newdata = pred_spline)

# plot 

ggplot(data = spline_data, aes(x_spline, y_spline))+ 
  geom_point()+ 
  geom_line(data= pred_spline, aes(y = poly3), color = "pink")+
  geom_line(data= pred_spline, aes(y = poly5), color = "purple")+ 
  geom_line(data= pred_spline, aes(y = poly10), color = "blue") + 
  theme_minimal()

# now we can compare with splines 

# for natural spline, df 3 -> there are 3 knots (this is what TA said, may/may not be true
# depending on degree of the polynomial?)
# for a normal cubic spline, df = 3 + # of knots. 
# calculating df, knots might not actually be relevant for this class, it seems like we will just 
# cross validate to pick the model, where we only care that higher df = more flexibility 

spline3 <- lm(y ~ ns(x, df =3), data = spline_data) 
spline5 <- lm(y ~ ns(x, df =5), data = spline_data) 
spline8 <- lm(y ~ ns(x, df =8), data = spline_data)

# plot 
pred_spline$sp3 <- predict(spline3, data = pred_spline)
pred_spline$sp5 <- predict(spline5, data = pred_spline)
pred_spline$sp8 <- predict(spline8, data = pred_spline)

ggplot(data = spline_data, aes(x,y))+ 
  geom_point()+ 
  geom_line(data = pred_spline, aes(y = sp3), color = "red")+ 
  geom_line(data = pred_spline, aes(y = sp5), color = "purple")+ 
  geom_line(data = pred_spline, aes(y = sp8), color = "blue")


ggplot(spline_data, aes(x = x, y = y)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 5), color = "red", se = TRUE) +
  theme_minimal() +
  labs(title = "Using geom_smooth with Splines",
       subtitle = "Natural Cubic Spline with df = 5",
       x = "X Variable",
       y = "Y Variable")



##Model Evaluation 



models <- list(
  "Poly 3" = poly3, 
  "Poly 5" = poly5, 
  "Poly 10" = poly10, 
  "Spline3" = spline3,
  "Spline5" = spline5,
  "Spline=8" = spline8
)


modelev <- data.frame( 
  Model = names(models), 
  R2 = sapply(models, function(mod) summary(mod)$r.squared),
  AdjR2 = sapply(models, function(mod) summary(mod)$adj.r.squared),
  AIC = sapply(models, AIC)
)

modelev
library(splines)

# plot with all models omg (first w/out CIs, second with. little messy)
ggplot(data = spline_data, aes(x = x_spline,y= y_spline))+
  geom_point()+ 
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 3), color = "red")+
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 5), color = "orange")+
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 8), color = "yellow")+
  geom_smooth(method = "lm", formula = y ~ poly(x, 3), color = "green")+
  geom_smooth(method = "lm", formula = y ~ poly(x, 5), color = "blue")+
  geom_smooth(method = "lm", formula = y ~ poly(x, 10), color = "purple")

ggplot(data = spline_data, aes(x = x_spline,y= y_spline))+
  geom_point()+ 
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 3), color = "red", se = FALSE)+
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 5), color = "orange", se = FALSE)+
  geom_smooth(method = "lm", formula = y ~ ns(x, df = 8), color = "yellow", se = FALSE)+
  geom_smooth(method = "lm", formula = y ~ poly(x, 3), color = "green", se = FALSE)+
  geom_smooth(method = "lm", formula = y ~ poly(x, 5), color = "blue", se = FALSE)+
  geom_smooth(method = "lm", formula = y ~ poly(x, 10), color = "purple", se = FALSE)+ 
  theme_minimal()+ 
  labs(title = "All Prediction Models", 
       xlab = "X", 
       ylab = "Y")










