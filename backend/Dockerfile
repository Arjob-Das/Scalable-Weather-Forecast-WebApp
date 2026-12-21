# syntax=docker/dockerfile:1.4

# Stage 1: Build the Spring Boot application with cached Maven repository
FROM maven:3.9.6-eclipse-temurin-21 AS build
ARG MVN_THREADS=1
WORKDIR /app

COPY pom.xml .
RUN --mount=type=cache,target=/root/.m2 \
    mvn dependency:go-offline -B

COPY src ./src
RUN --mount=type=cache,target=/root/.m2 \
    mvn clean package -DskipTests -T ${MVN_THREADS} -B

# Stage 2: Minimal JRE runtime image
FROM eclipse-temurin:21-jre-alpine
WORKDIR /app
COPY --from=build /app/target/backend-0.0.1-SNAPSHOT.jar app.jar
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
